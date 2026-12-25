"""Before / after table of benchmark statistics for generated sets (reads the realism feature cache).

For every set the median per genre of chosen statistics, on the ground-truth grid (`gt`, comparable
with the Harmonix column of the findings) or the tracked grid (`tracked`, comparable with FMA), plus
the tracker's beat / downbeat F and the number of tracks with a usable tracked bar grid. Sets must
have been run through `realism.py` before (features cached); uncached tracks are analysed here.

    $PY src/training/gen/compose/bench_compare.py --sets data/gen/tracks,data/gen/c4_a \
        [--first 4] [--json out.json]

`--first N` keeps the first N tracks per genre of every set (same seeds when the sets were made
with the same seed base), so a 60-track "before" set can be compared on the tracks of a small set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np

# (statistic, grid variant) shown in the table; real medians are in the bench findings.
STATS = [("a.chord.db_ratio", "tracked"), ("a.chord.per_bar", "tracked"), ("m.ssim.copies", "gt"), ("m.ssim.lag1", "gt"),
         ("m.ssim.lag4", "gt"), ("m.ssim.lag8", "gt"), ("m.var.hamming", "gt"), ("m.nov.contrast", "gt"),
         ("m.layers.mean", "gt"), ("m.layers.run_med", "gt"), ("m.loud.diff_std", "gt"), ("a.density.sub", "tracked"),
         ("a.density.himid", "tracked"), ("a.density.high", "tracked"), ("m.sync.mid", "gt"), ("m.sync.himid", "gt"),
         ("m.pos16.mid[0]", "gt"), ("a.ssim.lag1", "tracked"), ("a.ssim.lag8", "tracked"), ("a.var.hamming", "tracked")]


def set_table(set_dir: str, first: int | None) -> dict:
    """{genre: {statistic: median, 'n', 'beat_f', 'downbeat_f', 'grid_ok'}} of one generated set."""
    from gen.realism.extract import process
    from gen.realism.sources import discover_gen

    per: dict[str, list] = {}
    for ref in sorted(discover_gen(set_dir), key=lambda r: r.track_id):
        per.setdefault(ref.genre, []).append(ref)
    out: dict[str, dict] = {}
    for g, refs in per.items():
        rows = [process(r)["variants"] for r in (refs[:first] if first else refs)]
        d: dict = {"n": len(rows)}
        for key, var in STATS:
            name, _, idx = key.partition("[")
            vals = []
            for v in rows:
                x = v.get(var, {}).get("track", {}).get(name)
                if x is None:
                    continue
                x = np.asarray(x, dtype=float)
                x = float(x[int(idx[:-1])]) if idx else float(x)
                if np.isfinite(x):
                    vals.append(x)
            d[key] = float(np.median(vals)) if vals else None
        acc = [v["tracked"].get("tracker_acc", {}) for v in rows if "tracked" in v]
        d["beat_f"] = float(np.mean([a.get("beat_f", np.nan) for a in acc]))
        d["downbeat_f"] = float(np.mean([a.get("downbeat_f", np.nan) for a in acc]))
        d["grid_ok"] = int(sum(1 for v in rows if v.get("tracked", {}).get("n_bars", 0) >= 4))
        out[g] = d
    return out


def main() -> None:
    """Print one block per statistic: rows = sets, columns = genres."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", required=True, help="comma list of generated set directories")
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sets = a.sets.split(",")
    tabs = {s: set_table(s, a.first) for s in sets}
    genres = ["house", "techno", "dnb", "hiphop", "pop", "band"]
    keys = ["n", "grid_ok", "beat_f", "downbeat_f"] + [k for k, _ in STATS]
    var = dict(STATS)
    for k in keys:
        print(f"\n{k}" + (f" ({var[k]} grid)" if k in var else ""))
        for s in sets:
            cells = []
            for g in genres:
                x = tabs[s].get(g, {}).get(k)
                cells.append(f"{'-':>8s}" if x is None else f"{x:8.3f}" if isinstance(x, float) else f"{x:8d}")
            print(f"  {os.path.basename(s.rstrip('/')):12s}" + "".join(cells))
    print("\ncolumns: " + " ".join(genres))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(tabs, fh, indent=1)


if __name__ == "__main__":
    main()
