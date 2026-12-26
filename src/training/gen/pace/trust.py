"""How far a label can be trusted: compares every piece of the real songs with what a first network hears in the mix.

The labels of real songs are computed (from stems, or from notes whose loudness is a guess), so some are wrong. Where a network that
learned mostly from exact labels hears clearly another level, the label counts little; a step counts as much as its weaker side.
Generated tracks are exact and stay as they are.

Usage (repo root): $PY src/training/gen/pace/trust.py --run p1       # adds "trust" to data/gen/pace/labels.json
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # -> src

import argparse
import json

import numpy as np
import torch

from gen.pace.data import CACHE, LEVEL, PULSE, Song, targets
from gen.pace.features import FPS, SPEC
from gen.pace.labels import OUT
from gen.pace.net import PaceNet
from gen.pace.train import RUNS, curves

FULL, NONE = 0.45, 1.0  # octaves apart: full trust up to the first, none from the second


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(RUNS / args.run / "best.pt", map_location=dev, weights_only=False)
    net = PaceNet(ck["config"]["model"]).to(dev).eval()
    net.load_state_dict(ck["model"])
    rows = json.loads((OUT / "labels.json").read_text())
    seconds = {}
    for r in rows:
        r.pop("trust", None)
        path = SPEC / f"{r['name']}.npz"
        if r["source"] == "generated" or r.get("kind") == "voice" or not path.exists():
            continue
        with np.load(path) as z:
            CACHE[(r["name"], "clean")] = z["clean"]
        y = targets(r, len(CACHE[(r["name"], "clean")]))
        p = curves(net, Song(r["name"], r["source"], y, 1.0), "clean", dev)
        CACHE.clear()
        out = []
        for (a, _, pulse), z in zip(r["steps"], [s[0] for s in r["steps"][1:]] + [r["end"]]):
            i = slice(min(int((a + min(1.0, (z - a) / 3)) * FPS), len(y) - 1), max(int(z * FPS), int(a * FPS) + 2))
            q = p[:, i]
            if q.shape[1] == 0:
                out.append(0.0)
            elif not pulse:
                out.append(round(float(np.clip(1.6 - 2 * np.median(q[1]), 0, 1)), 2))
            else:
                off = abs(float(np.median(q[2])) - float(np.median(y[i, LEVEL]))) if np.median(q[1]) > 0.4 else 9
                out.append(round(float(np.clip((NONE - off) / (NONE - FULL), 0, 1)), 2))
            c = seconds.setdefault(r["source"] + ("-" + r["kind"] if "kind" in r else ""), np.zeros(2))
            c += [z - a, (z - a) * out[-1]]
        r["trust"] = out
        assert y[:, PULSE].max() <= 1
    (OUT / "labels.json").write_text(json.dumps(rows))
    print("[pace] trusted share of the time: " + ", ".join(f"{k} {c[1] / c[0]:.0%}" for k, c in seconds.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
