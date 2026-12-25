"""Labels of all prepared songs -> labels/<song>.json, plus events per minute per source (stats.json).

Only joins and drop-outs are labels. `switch_candidates` and `fill_candidates` are kept for looking at, but they
failed the check on generated tracks (README) and are never handed to training.

Usage (repo root): $PY src/training/gen/multitrack/make_labels.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import json

import numpy as np

from gen.multitrack.activity import make_grid, parts
from gen.multitrack.common import BEATS, CATALOG, LABELS, OUT, STEMS, write_json
from gen.multitrack.label import label_song

MIN_PLAYING = 3


def make(song: dict) -> dict:
    """Labels of one song, times on the time line of the mix."""
    b = json.loads((BEATS / f"{song['id']}.json").read_text())
    late = b["stems_late_s"]  # the released mix may start later than the stems
    with np.load(STEMS / f"{song['id']}.npz") as z:
        feat = {k: z[k] for k in z.files}
    grid = make_grid(np.array(b["beats"]) - late, np.array(b["downbeats"]) - late, feat["rms"].shape[1] / 50)
    r = label_song(feat, grid)
    r["n_playing"] = sum(bool(p.spans) for p in parts(feat, grid))

    def shift(evs: list[dict]) -> list[dict]:
        """Stem time -> mix time; what lies outside the mix is dropped."""
        return [{**e, "t": round(e["t"] + late, 3)} for e in evs if 0 <= e["t"] + late < b["dur"]]

    return {"id": song["id"], "dur": b["dur"], "bar_s": round(grid.bar_s, 3), "bars_tracked": grid.tracked, "mix": b["mix"], "mix_corr": b["mix_corr"],
            "n_stems": len(feat["ids"]), "n_playing": r["n_playing"], "enter": shift(r["enter"]), "leave": shift(r["leave"]),
            "unsure": [[round(a + late, 2), round(z + late, 2), t] for a, z, t in r["unsure"]],
            "switch_candidates": shift(r["switch"]), "fill_candidates": shift(r["deviation"]), "gap_bars": r["gap_bars"]}


def main() -> int:
    """CLI entry point."""
    songs = [s for s in json.loads(CATALOG.read_text()) if (BEATS / f"{s['id']}.json").exists() and (STEMS / f"{s['id']}.npz").exists()]
    agg = collections.defaultdict(lambda: collections.defaultdict(float))
    for old in LABELS.glob("*.json"):  # songs that left the catalogue
        if old.stem not in {s["id"] for s in songs}:
            old.unlink()
    for s in songs:
        r = make(s)
        if r["n_playing"] < MIN_PLAYING:  # an incomplete kit, not a song
            print(f"[labels] left out, only {r['n_playing']} parts play: {s['id']}")
            (LABELS / f"{s['id']}.json").unlink(missing_ok=True)
            continue
        write_json(LABELS / f"{s['id']}.json", r)
        for key in (s["source"], "all"):
            a = agg[key]
            a["songs"] += 1
            a["minutes"] += r["dur"] / 60
            a["stems"] += r["n_stems"]
            for t in ("enter", "leave", "switch_candidates", "fill_candidates"):
                a[t] += len(r[t])
                a[t + "_big"] += sum(e["sal"] >= 0.2 for e in r[t])
    stats = {}
    for key, a in agg.items():
        m = a["minutes"]
        stats[key] = {"songs": int(a["songs"]), "minutes": round(m, 1), "stems_per_song": round(a["stems"] / a["songs"], 1),
                      **{f"{t}_per_min": round(a[t] / m, 2) for t in ("enter", "leave", "enter_big", "leave_big", "switch_candidates", "fill_candidates")}}
        print(key, stats[key])
    write_json(OUT / "stats.json", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
