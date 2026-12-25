"""Regression reference: the user judged the Tension of the frozen reference run on his own
recordings as right ("User verdicts" in the status file). Its Tension curves on the 8 recordings are
stored once (review/tension_reference.npz); every later run is compared with them — correlation per
recording and where the curves differ most — so that a better number elsewhere cannot silently
trade this behaviour away.

Usage (repo root):
    $PY src/training/gen/pattern/regression_check.py --freeze v3-mix-long      # once
    $PY src/training/gen/pattern/regression_check.py --runs v3-mix mix-b gen-a
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.pattern.common import CHANNELS, DATA, FPS, REAL
from gen.pattern.infer import load_pred

REF = DATA / "review" / "tension_reference.npz"
SMOOTH_S = 1.0


def recordings() -> list[str]:
    """Ids of the user's recordings."""
    return [t["id"] for t in json.loads((REAL / "tracks.json").read_text()) if t["group"] == "rec"]


def smooth(x: np.ndarray) -> np.ndarray:
    """Moving average over SMOOTH_S."""
    k = np.ones(int(SMOOTH_S * FPS)) / int(SMOOTH_S * FPS)
    return np.convolve(x, k, mode="same")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", default=None, help="store this run's Tension curves as the reference (refuses to overwrite)")
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args(argv)
    ti = CHANNELS.index("tension")
    if args.freeze:
        if REF.exists():
            print(f"[regression] {REF} exists: the reference is not replaced")
        else:
            REF.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(REF, run=np.str_(args.freeze), **{r: load_pred(args.freeze, r)[ti] for r in recordings()})
            print(f"[regression] reference frozen from {args.freeze}")
    if not args.runs:
        return 0
    with np.load(REF) as z:
        ref = {k: z[k] for k in z.files if k != "run"}
        ref_run = str(z["run"])
    res: dict = {"reference": ref_run, "runs": {}}
    for run in args.runs:
        rows = {}
        for rec, a in ref.items():
            b = load_pred(run, rec)[ti][: a.size]
            sa, sb = smooth(a[: b.size]), smooth(b)
            d = np.abs(sa - sb)
            k = int(d.argmax())
            rows[rec] = {"r": round(float(np.corrcoef(sa, sb)[0, 1]), 3), "mean_abs_diff": round(float(d.mean()), 3),
                         "max_diff": round(float(d[k]), 3), "max_diff_at_s": round(k / FPS, 1),
                         "reference_there": round(float(sa[k]), 2), "run_there": round(float(sb[k]), 2)}
        res["runs"][run] = {"recordings": rows, "r_mean": round(float(np.mean([v["r"] for v in rows.values()])), 3),
                            "r_min": min(rows.items(), key=lambda kv: kv[1]["r"])[0]}
    L = [f"# Tension on the user's recordings: departure from the reference ({ref_run})", "",
         "Correlation of the Tension curves (smoothed over 1 s) and the largest difference, per recording.", "",
         "| run | mean r | " + " | ".join(r[:14] for r in ref) + " |", "|---|---|" + "---|" * len(ref)]
    for run, v in res["runs"].items():
        L.append(f"| {run} | {v['r_mean']} | " + " | ".join(f"{x['r']} (max {x['max_diff']} at {x['max_diff_at_s']} s: {x['reference_there']} → {x['run_there']})"
                                                            for x in v["recordings"].values()) + " |")
    out = DATA / "report"
    (out / "regression.json").write_text(json.dumps(res, indent=1))
    (out / "regression.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
