"""Joins and drop-outs against the computed marks of the held-out multitrack songs (artists no run has seen).

Per run and type: threshold with the best F on 60 multitrack TRAINING songs, then found / right / chance on the held-out
songs (causal decoder, one-to-one, +-1 s), split by the size of the change. Doubtful stretches are left out.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/multitrack_eval.py --runs v4.1 v6 v7
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random

import numpy as np
import torch

from gen.multitrack.multitrack_data import frame_mask, load_multitrack
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS
from gen.pattern.decode import FALL, stream_events
from gen.pattern.listener_errors import match
from gen.pattern.listener_eval import GRID, predict


def tally(tracks: list, P: dict, e: str, thr: float, shift: float = 0.0) -> np.ndarray:
    """[hits, references, detections, hits big, big references, hits small, small references]."""
    k, out = EVENTS.index(e), np.zeros(7)
    for t in tracks:
        known = frame_mask(t.lab)[k].astype(bool)
        fr = np.nonzero(t.imp[k])[0]
        size = t.imp[k][fr] / 255
        est = stream_events(P[t.name][CHANNELS.index(e)], thr, fall=FALL)[0]
        if shift:
            est = np.sort((est + int(shift * t.length)) % t.length)
        est = est[known[np.minimum(est, len(known) - 1)]] if len(est) else est
        a, b = match(fr / FPS, np.asarray(est) / FPS)
        big = size >= 0.2
        out += [a.sum(), len(fr), len(est), a[big].sum(), big.sum(), a[~big].sum(), (~big).sum()]
    return out


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, held = load_multitrack()
    train = random.Random(4).sample(train, 60)
    f1 = lambda c: 2 * c[0] / max(c[1] + c[2], 1)  # noqa: E731
    res = {}
    print(f"{len(held)} held-out songs")
    for run in args.runs:
        P, res[run] = predict(run, train + held, dev), {}
        for e in ("enter", "leave"):
            thr = max(GRID, key=lambda x: f1(tally(train, P, e, x)))
            c = tally(held, P, e, thr)
            ch = np.mean([tally(held, P, e, thr, s) for s in np.linspace(0.15, 0.85, 8)], axis=0)
            res[run][e] = {"f": round(f1(c), 3), "chance": round(f1(ch), 3), "found": round(c[0] / c[1], 3), "right": round(c[0] / max(c[2], 1), 3),
                           "big_found": round(c[3] / c[4], 3), "small_found": round(c[5] / c[6], 3), "threshold": round(float(thr), 2), "n": int(c[1])}
        print(run, json.dumps(res[run]), flush=True)
    (DATA / "report" / "multitrack.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
