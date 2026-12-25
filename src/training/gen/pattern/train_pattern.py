"""Train one pattern-model condition (causal TCN, heads of common.CHANNELS).

Conditions (`--train`):
    gen    generated train split only (all heads)
    mix    every batch = `--n-real` Harmonix chunks (beat / downbeat / boundary
           loss only) + generated chunks (all heads); use with `--init <gen run>`
           for "generated, then real for the heads that have real labels while
           the new heads keep learning from generated data"
    real   Harmonix only, from `--init`: the new heads get no loss at all —
           the control that shows how much they forget without generated batches
`--lookahead N` delays all labels by N frames (the model sees N frames of
future): a diagnostic upper bound, never a model to ship.

Fixed step budget, final weights are evaluated (no checkpoint selection, as
in the probe). Outputs in data/gen/pattern/runs/<name>/:
final.pt, last.pt (resumable), log.jsonl, config.json.

Usage (repo root):
    $PY src/training/gen/pattern/train_pattern.py --train gen --name gen-a
    $PY src/training/gen/pattern/train_pattern.py --train mix --name mix-b --init data/gen/pattern/runs/gen-a/final.pt
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from gen.pattern.agc import agc_batch
from gen.pattern.common import CHANNELS, FPS, GRID, RUNS, SET, SL_GRID
from gen.pattern.pattern_data import PatternSampler, iter_full_tracks, load_gen, load_real
from gen.pattern.pattern_loss import PatternLoss
from gen.pattern.pattern_model import build_pattern, build_pattern_from_config, load_checkpoint
from gen.probe.probe_metrics import pooled_f, track_counts
from gen.probe.train_probe import atomic_save, lr_factor, pick_device

from augment import AugmentConfig, MicAugment  # noqa: E402  (train/augment.py, read-only)
from model import count_parameters  # noqa: E402  (train/model.py)

TENSION = CHANNELS.index("tension")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, choices=["gen", "mix", "real"])
    ap.add_argument("--name", required=True, help="run name (folder under runs/)")
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--minutes", type=float, default=35.0, help="wall-clock safety cap")
    ap.add_argument("--size", default="small", choices=["tiny", "small", "base"])
    ap.add_argument("--augment", action="store_true",
                    help="room / phone-mic augmentation of every chunk (train/augment.py MicAugment: EQ, band limits, reverb, noise, compression, gain +-20 dB, dropouts)")
    ap.add_argument("--agc", action="store_true",
                    help="level normalisation of the live model (StreamingAGC) before the network, in training, evaluation and inference")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-real", type=int, default=8, help="real chunks per batch for --train mix")
    ap.add_argument("--grid-real-only", action="store_true",
                    help="mixed batches: beat / downbeat / boundary loss from the real chunks only (J5 ablation)")
    ap.add_argument("--mix-from-scratch", action="store_true", help="--train mix without --init (mixed batches from step 0)")
    ap.add_argument("--lag", action="store_true", help="add the repetition sensor (lag_model.LagNet) on top of --init")
    ap.add_argument("--ema", type=float, default=0.0, help="keep an exponential moving average of the weights and store that (e.g. 0.999)")
    ap.add_argument("--keep-tension", default=None, metavar="CKPT",
                    help="on the real chunks, keep Tension close to this checkpoint's (guards behaviour the user approved; real music has no Tension labels)")
    ap.add_argument("--boost-scenarios", type=float, default=1.0, help="sampling weight of the scenario tracks (tracks_v4x)")
    ap.add_argument("--lookahead", type=int, default=0, help="frames of future the model may see (diagnostic)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--tempo-range", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs", default=str(RUNS))
    return ap.parse_args(argv)


@torch.no_grad()
def grid_val(model: torch.nn.Module, tracks: list, device: torch.device, agc: bool = False) -> dict[str, float]:
    """Pooled beat / downbeat / boundary F of full tracks (probe metrics)."""
    model.eval()
    counts = []
    for group, mel in iter_full_tracks(tracks, device, agc=agc):
        p = torch.sigmoid(model(mel)[:, SL_GRID]).float().cpu().numpy()
        for b, tr in enumerate(group):
            n = tr.length
            counts.append(track_counts({k: p[b, i, :n] for i, k in enumerate(GRID)}, {k: tr.lab[:, i] for i, k in enumerate(GRID)}, FPS))
    model.train()
    return {m: round(pooled_f(counts, m), 4) for m in ("beat_f", "downbeat_f", "boundary_f_05s")}


def main(argv: list[str] | None = None) -> int:
    """Training entry point; returns a process exit code."""
    args = parse_args(argv)
    run_dir = Path(args.runs) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "final.pt").exists():
        print(f"[pattern] {args.name}: final.pt exists, nothing to do")
        return 0
    if args.train != "gen" and not args.init and not (args.train == "mix" and args.mix_from_scratch):
        print("[pattern] mix / real need --init <gen run>/final.pt")
        return 1
    device = pick_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Data ─────────────────────────────────────────────────────────────────
    # Load only what the run uses (a real-only run needs no generated training tracks, nobody needs the test split).
    gen_val_d, gen_splits = load_gen("val", lookahead=args.lookahead)
    gen_val = list(gen_val_d.values())
    gen_train = list(load_gen("train", lookahead=args.lookahead)[0].values()) if args.train != "real" else []
    real_train, real_val = [], []
    if args.train != "gen":
        real, real_splits = load_real()
        real_train = [real[n] for n in real_splits["train"]]
        real_val = [real[n] for n in real_splits["val"]]
    sampler = PatternSampler(gen_train, real_train, args.batch_size, args.n_real if args.train == "mix" else 0,
                             tempo_range=args.tempo_range, seed=args.seed, boost=args.boost_scenarios)
    print(f"[pattern] {args.name}: train={args.train} gen {len(gen_train)} real {len(real_train)} tracks, "
          f"real chunks per batch {sampler.n_real}/{args.batch_size}, lookahead {args.lookahead}, device {device}", flush=True)

    # ── Model ────────────────────────────────────────────────────────────────
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model = build_pattern_from_config(ck["config"]["model"])
        if args.lag and ck["config"]["model"].get("arch") != "lag":
            model = build_pattern_from_config({**ck["config"]["model"], "arch": "lag"})
            missing = model.load_state_dict(ck["model"], strict=False)
            assert not missing.unexpected_keys and all(k.startswith(("lag", "extra")) for k in missing.missing_keys)
        else:
            model.load_state_dict(ck["model"])
        print(f"[pattern] initialised from {args.init}")
    else:
        model = build_pattern(args.size)
    model.to(device)
    criterion = PatternLoss(FPS, grid_real_only=args.grid_real_only)
    teacher = None
    if args.keep_tension:
        teacher, _ = load_checkpoint(args.keep_tension, device)
    decay = [p for p in model.parameters() if p.dim() > 1]
    no_decay = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema else None
    arch = {"arch": "lag"} if type(model).__name__ == "LagNet" else {}
    config = {"model": {**model.cfg.to_dict(), **arch}, "args": vars(args), "fps": FPS, "params": count_parameters(model),
              "lookahead": args.lookahead, "agc": args.agc, "augment": args.augment, "set": SET}
    augment = MicAugment(AugmentConfig()) if args.augment else None
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    # ── Resume ───────────────────────────────────────────────────────────────
    step, elapsed_prev = 0, 0.0
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema = ck.get("ema", ema)
        step, elapsed_prev = ck["step"], ck["elapsed"]
        sampler.rng.setstate(ck["sampler_rng"])
        print(f"[pattern] resumed at step {step}")

    # ── Loop ─────────────────────────────────────────────────────────────────
    log = (run_dir / "log.jsonl").open("a")
    t_start = time.time() - elapsed_prev
    win_t0, sums, n_win = time.time(), {}, 0
    model.train()
    while step < args.steps:
        if time.time() - t_start > args.minutes * 60:
            print(f"[pattern] wall-clock cap {args.minutes} min reached at step {step}")
            break
        for g in opt.param_groups:
            # The schedule also follows the wall clock, so a run that hits its time cap still ends at a low rate.
            pos = max(step, int(args.steps * (time.time() - t_start) / (args.minutes * 60))) if step >= args.warmup_steps else step
            g["lr"] = args.lr * lr_factor(pos, args.steps, args.warmup_steps)
        batch = sampler.sample(device)
        mel = batch["mel"]
        with torch.no_grad():
            if augment is not None:
                mel = augment(mel)
            if args.agc:
                mel = agc_batch(mel)
        logits = model(mel)
        loss, parts = criterion(logits, batch["lab"], batch["is_gen"])
        real_rows = ~batch["is_gen"]
        if teacher is not None and sampler.n_real:
            with torch.no_grad():
                want = torch.sigmoid(teacher(mel[real_rows])[:, TENSION])
            loss = loss + 10.0 * torch.nn.functional.smooth_l1_loss(torch.sigmoid(logits[real_rows][:, TENSION]), want, beta=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if ema is not None:
            d = min(args.ema, (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema[k].lerp_(v.detach(), 1 - d)
                else:
                    ema[k].copy_(v)
        n_win += 1
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        if step % args.log_every == 0:
            dt = time.time() - win_t0
            print(f"[pattern] step {step}/{args.steps} " + " ".join(f"{k} {v / n_win:.4f}" for k, v in sums.items())
                  + f" | {n_win / dt:.1f} steps/s", flush=True)
            log.write(json.dumps({"step": step, "loss": {k: v / n_win for k, v in sums.items()},
                                  "elapsed_min": (time.time() - t_start) / 60}) + "\n")
            win_t0, sums, n_win = time.time(), {}, 0
        if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
            rec = {"step": step, "elapsed_min": (time.time() - t_start) / 60, "gen_val": grid_val(model, gen_val, device, args.agc)}
            if real_val:
                rec["hx_val"] = grid_val(model, real_val, device, args.agc)
            print(f"[pattern] eval {json.dumps(rec)}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "ema": ema,
                         "elapsed": time.time() - t_start, "sampler_rng": sampler.rng.getstate()}, last)

    elapsed = time.time() - t_start
    config.update({"steps_done": step, "train_minutes": elapsed / 60})
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    atomic_save({"model": ema if ema is not None else model.state_dict(), "config": config}, run_dir / "final.pt")
    print(f"[pattern] {args.name}: done, {step} steps in {elapsed / 60:.1f} min -> {run_dir / 'final.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
