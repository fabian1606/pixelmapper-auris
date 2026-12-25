"""Train the causal live model on the cache.

Example (from the repo root):
    data/.tools/venv/bin/python src/training/train/train.py \
        --size small --epochs 60 --minutes 240 --name small-v1

Writes to `data/train/runs/<name>/`:
    best.pt          best checkpoint by the composite val score
    last.pt          resumable state (model, optimizer, sampler RNG, clock)
    metrics.jsonl    one line per epoch (train loss parts, val metrics, timing)
    test_report.json / test_report.md   final test-split evaluation of best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Unsupported MPS ops fall back to CPU (must be set before importing torch).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from augment import AugmentConfig, MicAugment  # noqa: E402
from data import ChunkSampler, Track, iter_full_tracks, load_cache, state_class_weights  # noqa: E402
from losses import LiveLoss, LossConfig  # noqa: E402
from metrics import MetricAccumulator  # noqa: E402
from model import STATE_NAMES, build_model, count_parameters  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = REPO / "data" / "train" / "cache"
DEFAULT_RUNS = REPO / "data" / "train" / "runs"

# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="small", choices=["tiny", "small", "base"])
    ap.add_argument("--name", default=None, help="run name (default: <size>)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--minutes", type=float, default=0.0, help="wall-clock budget (0 = unlimited)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--runs", default=str(DEFAULT_RUNS))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--min-len", type=int, default=1024, help="min chunk frames")
    ap.add_argument("--max-len", type=int, default=2048, help="max chunk frames")
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="override (0 = cover train frames once)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--drop-oversample", type=float, default=0.25)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-tempo", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    ap.add_argument("--max-tracks", type=int, default=0, help="load at most N cache files (debug)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--no-test", action="store_true", help="skip the final test report")
    return ap.parse_args(argv)


# ── Helpers ──────────────────────────────────────────────────────────────────


def pick_device(name: str) -> torch.device:
    """MPS when available (fallback CPU), or the explicit choice."""
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        print("[train] MPS not available, using CPU")
        return torch.device("cpu")
    return torch.device(name)


def seed_all(seed: int) -> None:
    """Seeds python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_factor(progress: float, step: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to 2% over `progress` 0..1."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(max(progress, 0.0), 1.0)
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))


def to_jsonable(obj):
    """Replaces NaN with None recursively for strict JSON."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


# ── Evaluation ───────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(model: torch.nn.Module, tracks: list[Track], device: torch.device, fps: float,
             batch_size: int = 8) -> dict:
    """Full-track evaluation (causal, end-padded) -> metric dict."""
    model.eval()
    acc = MetricAccumulator(fps=fps)
    for group, mel in iter_full_tracks(tracks, device, batch_size):
        out = model(mel)
        probs = {
            "beat": torch.sigmoid(out["beat"]),
            "downbeat": torch.sigmoid(out["downbeat"]),
            "boundary": torch.sigmoid(out["boundary"]),
            "state": torch.softmax(out["state"], dim=-1),
            "tension": out["tension"],
            "energy": out["energy"],
            "bars_to_drop": out["bars_to_drop"],
        }
        probs = {k: v.float().cpu().numpy() for k, v in probs.items()}
        for b, tr in enumerate(group):
            n = tr.length
            pred = {k: v[b, :n] for k, v in probs.items()}
            acc.add_track(pred, tr.labels, bpm=tr.bpm)
    model.train()
    return acc.result()


def report_markdown(name: str, res: dict, info: dict) -> str:
    """Human-readable test report."""
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"  # noqa: E731
    lines = [
        f"# Autopilot model test report: {name}",
        "",
        f"- size: {info['size']}, parameters: {info['params']:,}, receptive field: {info['rf_frames']} frames "
        f"({info['rf_seconds']:.1f} s)",
        f"- best epoch: {info.get('best_epoch')}, test tracks: {res['n_tracks']}",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for key in ("score", "beat_f", "downbeat_f", "bar_phase_acc", "boundary_f_05s", "boundary_f_3s",
                "state_macro_f1", "state_acc", "drop_f", "drop_lead_lag_s", "drop_abs_lead_lag_s",
                "tension_mae_buildup", "energy_mae", "bars_to_drop_mae"):
        lines.append(f"| {key} | {f(res.get(key))} |")
    lines += ["", f"Drops: {res['drop_n_ref']} labelled, {res['drop_n_est']} predicted.", "",
              "## State F1", "", "| class | F1 |", "|---|---|"]
    for k, v in res["state_f1"].items():
        lines.append(f"| {k} | {f(v)} |")
    lines += ["", "## State confusion (rows = reference, cols = prediction)", "",
              "| ref \\ pred | " + " | ".join(STATE_NAMES) + " |", "|---" * (len(STATE_NAMES) + 1) + "|"]
    for name_i, row in zip(STATE_NAMES, res["state_confusion"]):
        lines.append(f"| {name_i} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


# ── Main ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """Training entry point; returns a process exit code."""
    args = parse_args(argv)
    name = args.name or args.size
    run_dir = Path(args.runs) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    seed_all(args.seed)
    print(f"[train] run {name} on {device}, torch {torch.__version__}")

    # ── Data ─────────────────────────────────────────────────────────────────
    cache = Path(args.cache)
    t0 = time.time()
    tracks, splits = load_cache(cache, args.max_tracks or None)
    print(f"[train] loaded {len(tracks)} tracks in {time.time() - t0:.1f}s "
          f"(train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])})")
    train_tracks = [tracks[n] for n in splits["train"]]
    val_tracks = [tracks[n] for n in splits["val"]]
    test_tracks = [tracks[n] for n in splits["test"]]
    if not train_tracks:
        print(f"[train] no training tracks in {cache}; nothing to do")
        return 1
    if not val_tracks:
        print("[train] WARNING: no val tracks, validating on up to 16 train tracks")
        val_tracks = train_tracks[:16]
    fps = float(np.median([t.fps for t in train_tracks]))

    sampler = ChunkSampler(train_tracks, args.batch_size, args.min_len, args.max_len,
                           tempo_range=0.0 if (args.no_tempo or args.no_augment) else AugmentConfig().tempo_range,
                           drop_oversample=args.drop_oversample, seed=args.seed)
    steps_per_epoch = args.steps_per_epoch or sampler.steps_per_epoch()
    total_steps = steps_per_epoch * args.epochs
    aug_cfg = AugmentConfig(enabled=not args.no_augment)
    augment = MicAugment(aug_cfg)

    # ── Model / optimisation ─────────────────────────────────────────────────
    model = build_model(args.size).to(device)
    n_params = count_parameters(model)
    rf = model.receptive_field()
    sw = state_class_weights(train_tracks, cache)
    print(f"[train] {args.size}: {n_params:,} params, receptive field {rf} frames ({rf / fps:.1f} s), "
          f"state weights {np.round(sw, 2).tolist()}, {steps_per_epoch} steps/epoch")
    loss_cfg = LossConfig(fps=fps)
    criterion = LiveLoss(loss_cfg, torch.from_numpy(sw)).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() > 1]
    no_decay = [p for n, p in model.named_parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    config = {
        "model": model.cfg.to_dict(),
        "augment": aug_cfg.to_dict(),
        "loss": loss_cfg.to_dict(),
        "args": vars(args),
        "fps": fps,
        "params": n_params,
        "receptive_field_frames": rf,
        "state_weights": sw.tolist(),
        "state_names": STATE_NAMES,
    }

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch, step, elapsed_prev, best_score, best_epoch = 0, 0, 0.0, -1.0, None
    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        elapsed_prev, best_score, best_epoch = ck["elapsed"], ck["best_score"], ck.get("best_epoch")
        sampler.rng.setstate(ck["sampler_rng"])
        # The checkpoint is loaded onto the training device; the RNG state must be a CPU ByteTensor.
        torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
        np.random.set_state(ck["numpy_rng"])
        print(f"[train] resumed at epoch {start_epoch}, step {step}, {elapsed_prev / 60:.1f} min used")
    elif args.resume:
        print("[train] --resume given but no last.pt; starting fresh")

    budget = args.minutes * 60.0
    t_start = time.time() - elapsed_prev
    metrics_path = run_dir / "metrics.jsonl"
    stop = False

    # ── Training loop ────────────────────────────────────────────────────────
    model.train()
    for epoch in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        sums: dict[str, float] = {}
        frames = 0
        win_t0, win_frames = time.time(), 0
        n_steps = 0
        for i in range(steps_per_epoch):
            elapsed = time.time() - t_start
            if budget > 0 and elapsed >= budget:
                print(f"[train] wall-clock budget of {args.minutes} min reached")
                stop = True
                break
            progress = max(step / max(total_steps, 1), elapsed / budget if budget > 0 else 0.0)
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(progress, step, args.warmup_steps)

            batch = sampler.sample(device)
            mel = augment(batch["mel"])
            out = model(mel)
            loss, parts = criterion(out, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            n_steps += 1
            n_fr = mel.shape[0] * mel.shape[1]
            frames += n_fr
            win_frames += n_fr
            parts["total"] = sum(loss_cfg.weights.get(k, 0.0) * v for k, v in parts.items())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if args.log_every and step % args.log_every == 0:
                dt = time.time() - win_t0
                print(f"[train] ep {epoch} step {i + 1}/{steps_per_epoch} loss {parts['total']:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {win_frames / dt:,.0f} frames/s "
                      f"({win_frames / dt / fps / 3600:.2f} h audio/s)", flush=True)
                win_t0, win_frames = time.time(), 0

        train_time = time.time() - ep_t0
        if n_steps == 0:
            break
        ev_t0 = time.time()
        val = evaluate(model, val_tracks, device, fps)
        eval_time = time.time() - ev_t0
        rec = {
            "epoch": epoch,
            "step": step,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": {k: v / n_steps for k, v in sums.items()},
            "train_time_s": train_time,
            "eval_time_s": eval_time,
            "train_frames_per_s": frames / max(train_time, 1e-9),
            "epoch_complete": n_steps == steps_per_epoch,
            "elapsed_min": (time.time() - t_start) / 60.0,
            "val": val,
        }
        with metrics_path.open("a") as fh:
            fh.write(json.dumps(to_jsonable(rec)) + "\n")
        improved = val["score"] > best_score
        print(f"[train] epoch {epoch} done: {n_steps} steps in {train_time:.0f}s "
              f"({frames / train_time:,.0f} frames/s), eval {eval_time:.0f}s | loss {rec['train_loss']['total']:.4f} "
              f"| val score {val['score']:.3f} beatF {val['beat_f']:.3f} downF {val['downbeat_f']:.3f} "
              f"phase {val['bar_phase_acc']:.3f} stateF1 {val['state_macro_f1']:.3f} dropF {val['drop_f']:.3f} "
              f"bndF3s {val['boundary_f_3s']:.3f} energyMAE {val['energy_mae']:.3f}"
              f"{'  *best*' if improved else ''}", flush=True)
        if improved:
            best_score, best_epoch = val["score"], epoch
            torch.save({"model": model.state_dict(), "config": {**config, "epoch": epoch},
                        "metrics": to_jsonable(val)}, run_dir / "best.pt")
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
            "elapsed": time.time() - t_start, "best_score": best_score, "best_epoch": best_epoch,
            "sampler_rng": sampler.rng.getstate(), "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(), "config": config,
        }, last_path)
        if stop:
            break

    # ── Final test report ────────────────────────────────────────────────────
    best_path = run_dir / "best.pt"
    if args.no_test or not best_path.exists():
        return 0
    if not test_tracks:
        print("[train] no test tracks; skipping test report")
        return 0
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    res = evaluate(model, test_tracks, device, fps)
    info = {"size": args.size, "params": n_params, "rf_frames": rf, "rf_seconds": rf / fps,
            "best_epoch": ck["config"].get("epoch")}
    (run_dir / "test_report.json").write_text(json.dumps(to_jsonable({"info": info, "test": res}), indent=2))
    (run_dir / "test_report.md").write_text(report_markdown(name, res, info))
    print(f"[train] test: score {res['score']:.3f} downbeatF {res['downbeat_f']:.3f} "
          f"stateF1 {res['state_macro_f1']:.3f} dropF {res['drop_f']:.3f} -> {run_dir / 'test_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
