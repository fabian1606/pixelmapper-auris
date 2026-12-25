"""Train one probe condition (beat / downbeat / boundary, causal tiny TCN).

Conditions (`--train`):
    real           Harmonix train split (optionally a `--real-fraction` subset)
    gen            generated set train split only (`--gen-set`)
    both           real (fraction) + generated, mixed per chunk (`--gen-weight`)
    gen_then_real  initialise from a gen-only run (`--init`), fine-tune on real
Every condition runs the same number of optimiser steps (`--steps`) with the
same seed, schedule and batch shape; `--minutes` is only a safety cap. No
checkpoint selection: the final weights are evaluated (selecting on Harmonix
val would leak real data into the gen-only condition).

Outputs in data/gen/probe/runs/<name>/: final.pt, last.pt
(resumable), log.jsonl (train loss + periodic Harmonix-val / gen-val pooled
F), config.json. Evaluate with eval_probe.py.

Usage (repo root):
    $PY src/training/gen/probe/train_probe.py --train real --name real-100 --steps 6000
    $PY src/training/gen/probe/train_probe.py --train real --real-fraction 0.1 --name real-010
    $PY src/training/gen/probe/train_probe.py --train gen --gen-set data/gen/probe/cache/tracks --name gen
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from gen.probe.common import FPS, HARMONIX_CACHE, RUNS
from gen.probe.probe_data import MixSampler, load_set, real_subset
from gen.probe.probe_eval_core import evaluate_tracks
from gen.probe.probe_loss import ProbeLoss
from gen.probe.probe_model import build_probe, build_probe_from_config

from losses import LossConfig  # noqa: E402  (train/losses.py)
from model import count_parameters  # noqa: E402  (train/model.py)

# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, choices=["real", "gen", "both", "gen_then_real"])
    ap.add_argument("--name", required=True, help="run name (folder under runs/)")
    ap.add_argument("--real-fraction", type=float, default=1.0, help="share of the Harmonix train split")
    ap.add_argument("--gen-set", default=None, help="converted generated cache dir (build_gen_cache.py)")
    ap.add_argument("--gen-weight", type=float, default=0.5, help="share of generated chunks for --train both")
    ap.add_argument("--init", default=None, help="checkpoint to start from (gen_then_real: gen run's final.pt)")
    ap.add_argument("--steps", type=int, default=6000, help="optimiser steps (equal for every condition)")
    ap.add_argument("--minutes", type=float, default=30.0, help="wall-clock safety cap")
    ap.add_argument("--size", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--tempo-range", type=float, default=0.08, help="tempo augmentation +- (0 = off)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--subset-seed", type=int, default=0, help="seed of the real-fraction subset")
    ap.add_argument("--eval-every", type=int, default=1000, help="steps between val logs (0 = off)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--harmonix", default=str(HARMONIX_CACHE))
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--log-every", type=int, default=200)
    return ap.parse_args(argv)


# ── Helpers ──────────────────────────────────────────────────────────────────


def pick_device(name: str) -> torch.device:
    """MPS > CUDA > CPU unless given explicitly."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to 2 % (as train/train.py)."""
    if step < warmup:
        return (step + 1) / warmup
    p = min(max(step / max(total, 1), 0.0), 1.0)
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))


def atomic_save(obj, path: Path) -> None:
    """torch.save via tmp + rename (interrupted runs never leave half files)."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ── Main ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """Training entry point; returns a process exit code."""
    args = parse_args(argv)
    run_dir = Path(args.runs) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "final.pt").exists():
        print(f"[probe] {args.name}: final.pt exists, nothing to do")
        return 0
    device = pick_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Data ─────────────────────────────────────────────────────────────────
    need_real = args.train in ("real", "both", "gen_then_real")
    need_gen = args.train in ("gen", "both")
    hx_tracks, hx_splits = load_set(args.harmonix)
    real_names = real_subset(hx_splits["train"], args.real_fraction, args.subset_seed)
    hx_val = [hx_tracks[n] for n in hx_splits["val"]]
    gen_tracks, gen_splits, gen_val = {}, {"train": [], "val": [], "test": []}, []
    if args.gen_set:
        gen_tracks, gen_splits = load_set(args.gen_set)
        gen_val = [gen_tracks[n] for n in gen_splits["val"]]
    if need_gen and not gen_splits["train"]:
        print("[probe] --gen-set with a train split is required for this condition")
        return 1
    pools, weights = [], []
    if need_real:
        pools.append([hx_tracks[n] for n in real_names])
        weights.append(1.0 - (args.gen_weight if need_gen else 0.0))
    if need_gen:
        pools.append([gen_tracks[n] for n in gen_splits["train"]])
        weights.append(args.gen_weight if need_real else 1.0)
    # Test tracks are never needed for training: free them early (RAM).
    for n in hx_splits["test"]:
        hx_tracks.pop(n, None)
    sampler = MixSampler(pools, weights, args.batch_size, tempo_range=args.tempo_range, seed=args.seed)
    hours = [sum(t.length for t in p) / FPS / 3600 for p in pools]
    print(f"[probe] {args.name}: train={args.train} real tracks {len(real_names) if need_real else 0}, "
          f"gen tracks {len(gen_splits['train']) if need_gen else 0}, pool hours {np.round(hours, 1).tolist()}, "
          f"weights {weights}, device {device}", flush=True)

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_probe(args.size)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model = build_probe_from_config(ck["config"]["model"])
        model.load_state_dict(ck["model"])
        print(f"[probe] initialised from {args.init}")
    elif args.train == "gen_then_real":
        print("[probe] gen_then_real needs --init <gen run>/final.pt")
        return 1
    model.to(device)
    loss_cfg = LossConfig(fps=FPS)
    criterion = ProbeLoss(loss_cfg)
    decay = [p for p in model.parameters() if p.dim() > 1]
    no_decay = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    config = {"model": model.cfg.to_dict(), "loss": loss_cfg.to_dict(), "args": vars(args), "fps": FPS,
              "params": count_parameters(model), "real_tracks": real_names if need_real else [],
              "gen_train_tracks": len(gen_splits["train"]) if need_gen else 0, "pool_hours": hours}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    # ── Resume ───────────────────────────────────────────────────────────────
    step, elapsed_prev = 0, 0.0
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, elapsed_prev = ck["step"], ck["elapsed"]
        sampler.rng.setstate(ck["sampler_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
        print(f"[probe] resumed at step {step}")

    # ── Loop ─────────────────────────────────────────────────────────────────
    log = (run_dir / "log.jsonl").open("a")
    t_start = time.time() - elapsed_prev
    win_t0, sums, n_win = time.time(), {}, 0
    model.train()
    while step < args.steps:
        if time.time() - t_start > args.minutes * 60:
            print(f"[probe] wall-clock cap {args.minutes} min reached at step {step}")
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, args.steps, args.warmup_steps)
        batch = sampler.sample(device)
        out = model(batch["mel"])
        loss, parts = criterion(out, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        n_win += 1
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        if step % args.log_every == 0:
            dt = time.time() - win_t0
            print(f"[probe] step {step}/{args.steps} " + " ".join(f"{k} {v / n_win:.4f}" for k, v in sums.items())
                  + f" | {n_win / dt:.1f} steps/s", flush=True)
            log.write(json.dumps({"step": step, "loss": {k: v / n_win for k, v in sums.items()},
                                  "elapsed_min": (time.time() - t_start) / 60}) + "\n")
            win_t0, sums, n_win = time.time(), {}, 0
        if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
            rec = {"step": step, "elapsed_min": (time.time() - t_start) / 60}
            for tag, tracks in (("hx_val", hx_val), ("gen_val", gen_val)):
                if tracks:
                    res = evaluate_tracks(model, tracks, device)["summary"]
                    rec[tag] = {m: res[m]["pooled"] for m in res if m != "n_tracks"}
            print(f"[probe] eval {json.dumps(rec)}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            model.train()
            atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                         "elapsed": time.time() - t_start, "sampler_rng": sampler.rng.getstate(),
                         "torch_rng": torch.get_rng_state()}, last)

    elapsed = time.time() - t_start
    config.update({"steps_done": step, "train_minutes": elapsed / 60})
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    atomic_save({"model": model.state_dict(), "config": config}, run_dir / "final.pt")
    print(f"[probe] {args.name}: done, {step} steps in {elapsed / 60:.1f} min -> {run_dir / 'final.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
