"""Thresholds for real music without labels: rate matching.

The thresholds tuned on generated tracks (runs/<run>/thresholds.json) are too
strict or too loose on real music, because the model is less sure there. With
no real labels, the only label-free anchor is how OFTEN things happen: for each
event type this picks the threshold at which the model fires on the ~100 FMA
tracks as often per minute as such events occur in the generated set's truth
(section changes: the generated sections' rate). This fixes the amount of
events, not their correctness — the viewer's sliders start here.

Writes runs/<run>/thresholds_real.json.

Usage (repo root):
    $PY src/training/gen/pattern/calibrate_real.py --run mix-b
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.pattern.common import CHANNELS, EVENTS, FPS, REAL, RUNS, TARGETS
from gen.pattern.decode import event_frames
from gen.pattern.infer import load_pred

from metrics import pick_peaks  # noqa: E402  (train/metrics.py)

GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
BOUNDARY_PER_MIN = 2.3  # section starts per minute in the generated set (4372 sections / 1916 min)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    target = {**json.loads((TARGETS / "stats.json").read_text())["events_per_min"], "boundary": BOUNDARY_PER_MIN}
    tracks = [t for t in json.loads((REAL / "tracks.json").read_text()) if t["group"] == "fma"]
    probs = [load_pred(args.run, t["id"]) for t in tracks]
    minutes = sum(p.shape[1] for p in probs) / FPS / 60
    tuned = json.loads((RUNS / args.run / "thresholds.json").read_text())
    out, rates = dict(tuned), {}
    for typ in EVENTS + ("boundary",):
        c = CHANNELS.index(typ)
        count = (lambda p, t: pick_peaks(p[c], t, int(2 * FPS)).size) if typ == "boundary" else (lambda p, t: event_frames(p[c], t).size)
        per_min = {t: sum(count(p, t) for p in probs) / minutes for t in GRID}
        best = min(GRID, key=lambda t: abs(per_min[t] - target[typ]))
        out[typ] = best
        rates[typ] = {"target_per_min": target[typ], "threshold": best, "per_min": round(per_min[best], 2),
                      "generated_threshold": tuned.get(typ, 0.4 if typ == "boundary" else 0.5),
                      "per_min_at_generated_threshold": round(per_min.get(tuned.get(typ, 0.4), float("nan")), 2)}
    (RUNS / args.run / "thresholds_real.json").write_text(json.dumps(out, indent=1))
    (RUNS / args.run / "thresholds_real_info.json").write_text(json.dumps(rates, indent=1))
    for typ, r in rates.items():
        print(f"{typ:10s} threshold {r['generated_threshold']} -> {r['threshold']}  ({r['per_min_at_generated_threshold']} -> {r['per_min']} per min, "
              f"target {r['target_per_min']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
