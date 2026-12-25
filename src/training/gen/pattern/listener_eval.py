"""Compares runs on the held-out real songs of the listening model (never trained on by any run).

Per run: event thresholds are chosen on the annotated TRAINING songs (best F), then Tension correlation and
event agreement (one-to-one, +-1 s, causal decoder) are measured on the held-out songs, with a time-shift control.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/listener_eval.py --runs v4.1 v6
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np
import torch

from gen.pattern.astra_score import hits
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, REGS, RUNS
from gen.pattern.decode import FALL, stream_events
from gen.pattern.listener_data import load_listener
from gen.pattern.pattern_data import COL, iter_full_tracks
from gen.pattern.pattern_model import load_checkpoint, probabilities

TOL = 1.0
GRID = np.arange(0.1, 0.95, 0.05)


def f1(h: float, n: int, m: int) -> float:
    """F score."""
    return 2 * h / max(n + m, 1)


@torch.no_grad()
def predict(run: str, tracks: list, dev: torch.device) -> dict:
    """track name -> probabilities (C, T)."""
    model, cfg = load_checkpoint(str(RUNS / run / "final.pt"), dev)
    out = {}
    for group, mel in iter_full_tracks(tracks, dev, batch_size=4, agc=cfg["agc"]):
        p = probabilities(model(mel)).float().cpu().numpy()
        out.update({t.name: p[b, :, : t.length] for b, t in enumerate(group)})
    return out


def counts(tracks: list, P: dict, e: str, thr: float, shift: bool = False) -> tuple[float, int, int]:
    """(hits, references, detections) of one event type."""
    h = n = m = 0
    for t in tracks:
        ref = np.nonzero(t.imp[EVENTS.index(e)])[0] / FPS
        est = stream_events(P[t.name][CHANNELS.index(e)], thr, fall=FALL)[0] / FPS
        dur = t.length / FPS
        n, m = n + len(ref), m + len(est)
        h += np.mean([hits(ref, (est + o) % dur, TOL) for o in np.linspace(12, dur - 12, 15)]) if shift else hits(ref, est, TOL)
    return h, n, m


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, held = load_listener()
    ti, col = CHANNELS.index("tension"), COL["reg"].start + REGS.index("tension")
    res = {"n_train": len(train), "n_held": len(held), "runs": {}}
    print(f"held out: {len(held)} real songs")
    for run in args.runs:
        P = predict(run, train + held, dev)
        rs = [np.corrcoef(P[t.name][ti], t.lab[:, col])[0, 1] for t in held if t.lab[:, col].std() > 2]
        pool = np.corrcoef(np.concatenate([P[t.name][ti] for t in held]), np.concatenate([t.lab[:, col] for t in held]))[0, 1]
        r = {"tension_r": round(float(pool), 3), "tension_r_median": round(float(np.median(rs)), 3), "events": {}, "thresholds": {}}
        for e in EVENTS:
            thr = max(GRID, key=lambda x: f1(*counts(train, P, e, x)))
            h, n, m = counts(held, P, e, thr)
            c = counts(held, P, e, thr, shift=True)[0]
            r["thresholds"][e] = round(float(thr), 2)
            r["events"][e] = {"f": round(f1(h, n, m), 3), "chance": round(f1(c, n, m), 3), "found": f"{h}/{n}", "right": f"{h}/{m}"}
        by = {g: round(float(np.mean([x for x, t in zip(rs, [t for t in held if t.lab[:, col].std() > 2]) if t.genre == g] or [np.nan])), 2) for g in sorted({t.genre for t in held})}
        r["tension_by_genre"] = by
        res["runs"][run] = r
        print(run, json.dumps(r))
    (DATA / "report" / "listener.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
