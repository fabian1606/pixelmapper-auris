"""Real-music check: JazzSAMBA says for every section which musicians play (people wrote it down, on the song's bar
grid). A musician who is listed in a section but not in the one before joins there, the other way round drops out.
Compared with our joins / drop-outs of the same instrument within two bars (players come in with a pick-up and
finish their phrase after the section line), and the tracked bars with the annotated ones.

Usage (repo root): $PY src/training/gen/multitrack/check_jazzsamba.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import csv
import json

import numpy as np

from gen.multitrack.check_generated import match
from gen.multitrack.common import CATALOG, LABELS, OUT, RAW, STEMS, write_json
from gen.multitrack.activity import make_grid, parts
from gen.multitrack.common import BEATS
from gen.multitrack.stem_features import FPS_S
from gen.realism.beats import f_measure


def rows(path) -> list[dict]:
    """CSV as dicts."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    """CLI entry point."""
    ev = collections.defaultdict(lambda: [0, 0, 0, []])
    bar_f, frames, n = [], [], 0
    for s in json.loads(CATALOG.read_text()):
        if s["source"] != "jazzsamba" or not (LABELS / f"{s['id']}.json").exists():
            continue
        d = (RAW / s["mix"]).parent / "annotations"
        sec, who = rows(d / "sections.csv"), collections.defaultdict(set)
        for r in rows(d / "section_musicians.csv"):
            who[r["section_index"]].add(r["instrument"])
        bars = np.array([float(r["start_time"]) for r in rows(d / "bars.csv")])
        bar = float(np.median(np.diff(bars)))
        b = json.loads((BEATS / f"{s['id']}.json").read_text())
        bar_f.append(f_measure(bars, np.array(b["downbeats"])))
        with np.load(STEMS / f"{s['id']}.npz") as z:
            feat = {k: z[k] for k in ("rms", "band", "groups", "ids")}
        ps = parts(feat, make_grid(b["beats"], b["downbeats"], feat["rms"].shape[1] / FPS_S))
        n += 1
        end = float(sec[-1]["end_time"])
        for inst in set().union(*who.values()):
            mine = [p for p in ps if str(feat["ids"][p.stem]).replace("-", "_").startswith(inst)]
            if not mine:
                continue
            on = [inst in who[r["section_index"]] for r in sec]
            ref = {"enter": [float(sec[i]["start_time"]) for i in range(1, len(sec)) if on[i] and not on[i - 1]],
                   "leave": [float(sec[i]["start_time"]) for i in range(1, len(sec)) if on[i - 1] and not on[i]]}
            est = {"enter": [a / FPS_S for a, _ in mine[0].spans if a / FPS_S > 2 * bar], "leave": [z_ / FPS_S for _, z_ in mine[0].spans if z_ / FPS_S < end - 4 * bar]}
            t = (np.array([float(r["start_time"]) for r in sec]) + bar, np.array([float(r["end_time"]) for r in sec]) - bar)
            play = np.zeros(feat["rms"].shape[1], bool)
            for a, z_ in mine[0].spans:
                play[a:z_] = True
            frames += [float(np.mean(play[int(a * FPS_S) : int(e * FPS_S)] == o)) for a, e, o in zip(*t, on) if e - a > 2]
            for e in ("enter", "leave"):
                R = [x for x in ref[e] if e == "enter" or x < end - 4 * bar]
                m = match(R, est[e], 2 * bar)
                c = ev[e]
                c[0] += len(m); c[1] += len(R); c[2] += len(est[e]); c[3] += [est[e][j] - R[i] for i, j in m]  # noqa: E702
    res = {"songs": n, "bars_f": round(float(np.median(bar_f)), 3), "section_time_agreement": round(float(np.mean(frames)), 3),
           **{e: {"annotated": r, "ours": m, "both": h, "found": round(h / max(r, 1), 2), "right": round(h / max(m, 1), 2), "median_offset_s": round(float(np.median(o)), 2)} for e, (h, r, m, o) in ev.items()}}
    write_json(OUT / "check_jazzsamba.json", res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
