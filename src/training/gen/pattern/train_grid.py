"""Trains the beat / bar network on Harmonix (human beats and sections) plus the annotated real songs with Beat This'
beats (beat_teacher.py), from scratch in a larger size. Sections are learned from Harmonix only.

The best checkpoint on the Harmonix validation songs is kept. Waits on battery, resumes from last.pt.
Prints the new network and `--compare` on Harmonix validation and on the held-out real songs.

`--wide` (v10-grid): the varied songs of beat_wide.py instead, with a mask where the teacher is unsure, plus RWC Popular (beats by
people); the checkpoint must also be good on development songs of that kind.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/train_grid.py --name v8-grid --minutes 75
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from gen.pattern.agc import agc_batch
from gen.pattern.beat_teacher import load_beat_songs
from gen.pattern.beat_wide import BEAT_OK, BOUND_OK, DOWN_OK, load_rwc_beats, load_teacher_songs, near, weights
from gen.pattern.common import FPS, RUNS, SL_GRID
from gen.pattern.pattern_data import COL, PatternSampler, iter_full_tracks, load_real
from gen.pattern.pattern_loss import GRID_POS, GRID_W
from gen.pattern.pattern_model import build_pattern, load_checkpoint
from gen.pattern.power import keep_awake, wait_for_ac
from gen.pattern.train_pattern import grid_val
from gen.probe.train_probe import atomic_save, lr_factor

from augment import AugmentConfig, MicAugment  # noqa: E402  (train/augment.py)
from losses import soft_boundary, widen_events  # noqa: E402  (train/losses.py)
from metrics import pick_peaks  # noqa: E402  (train/metrics.py)
from model import count_parameters  # noqa: E402  (train/model.py)


def grid_loss(z: torch.Tensor, lab: torch.Tensor, human: torch.Tensor) -> torch.Tensor:
    """Beat and downbeat on every row, sections on the rows with human labels only."""
    g = lab[:, :, COL["grid"]].float()
    want = [widen_events(g[:, :, 0], 0.5), widen_events(g[:, :, 1], 0.5), soft_boundary(g[:, :, 2], 0.25 * FPS, int(round(0.5 * FPS)))]
    total = z.sum() * 0
    for i, (w, pw) in enumerate(zip(GRID_W, GRID_POS)):
        rows = human if i == 2 else torch.ones_like(human)
        if rows.any():
            total = total + w * F.binary_cross_entropy_with_logits(z[rows][:, i], want[i][rows], pos_weight=torch.tensor(pw, device=z.device))
    return total


def masked_loss(z: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    """grid_loss for `--wide`: every output counts only where its bit in the `state` column is set, or in padding (4)."""
    g, s = lab[:, :, COL["grid"]].float(), lab[:, :, COL["state"].start]
    want = [widen_events(g[:, :, 0], 0.5), widen_events(g[:, :, 1], 0.5), soft_boundary(g[:, :, 2], 0.25 * FPS, int(round(0.5 * FPS)))]
    total = z.sum() * 0
    for i, (w, pw, bit) in enumerate(zip(GRID_W, GRID_POS, (BEAT_OK, DOWN_OK, BOUND_OK))):
        m = (((s & bit) > 0) | (s == 4)).float()
        b = F.binary_cross_entropy_with_logits(z[:, i], want[i], pos_weight=torch.tensor(pw, device=z.device), reduction="none")
        total = total + w * (b * m).sum() / m.sum().clamp_min(1)
    return total


@torch.no_grad()
def wide_val(model: torch.nn.Module, tracks: list, dev: torch.device) -> dict[str, float]:
    """Mean F over songs of the plain peaks (+-70 ms), counted only where the reference can be trusted."""
    model.eval()
    out = {"beat": [], "one": []}
    for group, mel in iter_full_tracks(tracks, dev, batch_size=4, agc=True):
        p = torch.sigmoid(model(mel)[:, SL_GRID]).float().cpu().numpy()
        for b, t in enumerate(group):
            for k, (name, bit) in enumerate((("beat", BEAT_OK), ("one", DOWN_OK))):
                ok = (t.lab[:, COL["state"].start] & bit) > 0
                ref, est = (np.asarray(f)[ok[np.asarray(f, int)]] / FPS for f in (np.nonzero(t.lab[:, k])[0], pick_peaks(p[b, k, : t.length], 0.4, 5)))
                if len(ref) > 8:
                    out[name].append(2 * near(ref, est).sum() / max(len(ref) + len(est), 1))
    model.train()
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", default="base")
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--n-human", type=int, default=9, help="Harmonix rows per batch of 16")
    ap.add_argument("--eval-minutes", type=float, default=8)
    ap.add_argument("--compare", default="v5-grid")
    ap.add_argument("--wide", action="store_true", help="varied songs with masks (beat_wide.py)")
    ap.add_argument("--rwc", type=float, default=0.22, help="--wide: share of RWC Popular among the rows with human beats")
    ap.add_argument("--ignore-battery", action="store_true")
    args = ap.parse_args()
    out = RUNS / args.name
    if (out / "final.pt").exists():
        print(f"[grid] {args.name} is finished")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    if not args.ignore_battery:
        wait_for_ac()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(1)
    tracks, splits = load_real()
    human, val = [tracks[n] for n in splits["train"]], [tracks[n] for n in splits["val"]]
    dev_sets: dict[str, list] = {}
    if args.wide:
        taught, held = load_teacher_songs()
        played, dev_sets["rwc"] = load_rwc_beats()
        dev_sets["bands"] = [t for t in held if t.genre.startswith("stems-") or t.genre in ("band", "quiet", "vocal", "slowbuild")]
        for t in human:
            t.lab[:, COL["state"].start] = BEAT_OK | DOWN_OK | BOUND_OK
        sampler = PatternSampler(taught, human + played, 16, args.n_human, seed=1)
        n = np.array([t.length for t in human], np.float64)
        q = np.array([t.length for t in played], np.float64)
        sampler.cum[False] = np.cumsum(np.concatenate([n / n.sum() * (1 - args.rwc), q / q.sum() * args.rwc]))
        w = weights(taught)
        sampler.cum[True] = np.cumsum(w / w.sum())
        assert len(sampler.pools[True]) == len(taught) and len(sampler.pools[False]) == len(human) + len(played)
        assert not any("RWC_G" in t.name for t in taught + human + played), "RWC Genre is the test"
    else:
        taught, held = load_beat_songs()
        sampler = PatternSampler(taught, human, 16, args.n_human, seed=1)  # `is_gen` marks the rows with Beat This' beats here
    model = build_pattern(args.size).to(dev).train()
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    aug = MicAugment(AugmentConfig())
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.dim() > 1], "weight_decay": 1e-2},
                             {"params": [p for p in model.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=args.lr)
    config = {"model": model.cfg.to_dict(), "agc": True, "augment": True, "fps": FPS, "params": count_parameters(model), "args": vars(args)}
    print(f"[grid] {args.name}: {config['params']} parameters | Harmonix {len(human)}, Beat This {len(taught)}{f', RWC {len(played)}' if args.wide else ''} "
          f"| validation {len(val)}, held out {len(held)} { {n: len(t) for n, t in dev_sets.items()} }", flush=True)
    step, spent, best = 0, 0.0, {"score": -1.0}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema, step, spent, best = ck["ema"], ck["step"], ck["spent"], ck["best"]
        sampler.rng.setstate(ck["rng"])
        print(f"[grid] resumed at step {step}", flush=True)
    shadow = build_pattern(args.size).to(dev)
    budget, last_eval, losses = args.minutes * 60, spent, []
    while step < args.steps and spent < budget:
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(max(step, int(args.steps * spent / budget)) if step > 300 else step, args.steps, 300)
        b = sampler.sample(dev)
        with torch.no_grad():
            mel = agc_batch(aug(b["mel"]))
        z = model(mel)[:, SL_GRID]
        loss = masked_loss(z, b["lab"]) if args.wide else grid_loss(z, b["lab"], ~b["is_gen"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()  # 3 instead of 7 GB: the changing chunk lengths pile up in the cache
        d = min(0.999, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            ema[k].lerp_(v.detach(), 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        if step % 20 == 0:
            losses.append(loss.item())
            if not np.isfinite(losses[-1]):
                raise RuntimeError(f"loss is not finite at step {step}")
        spent += min(time.time() - t0, 30)
        if spent - last_eval > args.eval_minutes * 60 or step == args.steps or spent >= budget:
            last_eval = spent
            shadow.load_state_dict(ema)
            v = grid_val(shadow, val, dev, True)
            v.update({f"{n}_{k}": x for n, ts in dev_sets.items() for k, x in wide_val(shadow, ts, dev).items()})
            v["score"] = round(float(np.mean(list(v.values()))), 4)
            print(f"[grid] {time.strftime('%H:%M')} step {step} {spent / 60:.0f} min loss {np.mean(losses or [0]):.3f} {json.dumps(v)}", flush=True)
            losses = []
            if v["score"] > best["score"]:
                best = {**v, "step": step}
                atomic_save({"model": {k: x.cpu() for k, x in ema.items()}, "config": {**config, "best": best}}, out / "best.pt")
            atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "ema": ema, "step": step, "spent": spent, "best": best,
                         "rng": sampler.rng.getstate()}, out / "last.pt")
        if step % 50 == 0 and not args.ignore_battery:
            wait_for_ac()
    os.replace(out / "best.pt", out / "final.pt")
    (out / "config.json").write_text(json.dumps({**config, "best": best, "steps_done": step}, indent=1))
    for name in (args.name, args.compare):
        net = load_checkpoint(str(RUNS / name / "final.pt"), dev)[0]
        print(f"[grid] {name}: Harmonix validation {grid_val(net, val, dev, True)} "
              + (f"| development {({n: wide_val(net, ts, dev) for n, ts in dev_sets.items()})}" if args.wide else
                 f"| held-out real songs (Beat This as reference) {grid_val(net, held, dev, True) if held else None}"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
