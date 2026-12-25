"""Checks the annotations of the listening model (astra_prep.py): files, hidden controls, repeats, and
agreement of our model with it on real songs.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/astra_score.py [--run v4.1]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from collections import Counter

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from gen.pattern.astra_prep import KEY, WORK
from gen.pattern.common import CHANNELS, EVENTS, FPS, REAL, REGS
from gen.pattern.decode import stream_events
from gen.pattern.pattern_data import COL, load_gen_track

STEP, TOL = 0.5, 2.0  # curve step, event tolerance in seconds (about one bar)


def curve(d: dict, n: int) -> np.ndarray:
    """Tension on a 0.5 s grid of n points."""
    t = np.arange(n) * STEP
    if "tension_points" in d:
        p = np.asarray(d["tension_points"], float)
        return np.interp(t, p[:, 0], p[:, 1])
    y = np.asarray(d["tension"], float)
    return np.interp(t, np.arange(len(y)) * STEP, y)


def hits(a: np.ndarray, b: np.ndarray, tol: float = TOL) -> int:
    """One-to-one matches within tol."""
    if not len(a) or not len(b):
        return 0
    m = np.abs(np.subtract.outer(a, b)) <= tol
    r, c = linear_sum_assignment(-m.astype(float))
    return int(m[r, c].sum())


def compare(name: str, pairs: list[tuple]) -> None:
    """Prints agreement of (reference curve, events) with (judge curve, events), list of (yr, er, yj, ej, duration)."""
    a, b = np.concatenate([p[0] for p in pairs]), np.concatenate([p[2] for p in pairs])
    rs = [np.corrcoef(p[0], p[2])[0, 1] for p in pairs if p[0].std() > 0.01 and p[2].std() > 0.01]
    print(f"{name}: {len(pairs)} songs, Tension r pooled {np.corrcoef(a, b)[0, 1]:.2f}, median {np.median(rs):.2f}")
    for ty in EVENTS:
        h = n = m = 0
        ch = 0.0
        for _, er, _, ej, dur in pairs:
            x, y = (np.array([t for t, e in ev if e == ty]) for ev in (er, ej))
            h, n, m = h + hits(x, y), n + len(x), m + len(y)
            ch += np.mean([hits(x, (y + o) % dur) for o in np.linspace(12, dur - 12, 15)]) if len(y) else 0
        print(f"   {ty:10s} reference {n:4d}, judge {m:4d}, agree {h:4d} (chance {ch:.0f}) | of the judge's {h / max(m, 1):.0%} right, {h / max(n, 1):.0%} of the reference found")


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="v4.1")
    args = ap.parse_args()
    key = json.loads(KEY.read_text())["key"]
    good, bad, short = {}, [], []
    for f in sorted((WORK / "out").glob("s*.json")):
        try:
            d = json.loads(f.read_text())
            ex = sorted((WORK / "songs" / f.stem).glob("*.wav"))
            dur = (len(ex) - 1) * 18 + sf.info(ex[-1]).duration
            ev = [(float(e["t"]), e["type"]) for e in d["events"]]
            y = curve(d, int(dur / STEP))
            assert all(0 <= t <= dur + 1 and e in EVENTS for t, e in ev) and y.min() >= 0 and y.max() <= 1
            good[f.stem] = (d, y, ev, dur, len(set(d.get("heard", []))) / len(ex))
        except Exception as exc:  # report, keep going
            bad.append((f.stem, repr(exc)[:90]))
    print(f"files {len(good)} good, {len(bad)} bad {bad}")
    print("kinds", Counter(key[i]["kind"] for i in good), "| share of excerpts heard: median",
          round(float(np.median([g[4] for g in good.values()])), 2), "min", round(min(g[4] for g in good.values()), 2))
    real = [i for i in good if key[i]["kind"] == "real"]
    print("real songs per genre", Counter(key[i]["genre"] for i in real), "| genre named as the archive does",
          f"{np.mean([good[i][0].get('genre') == key[i]['genre'] for i in good]):.0%}")
    print("events per minute", {e: round(sum(sum(t == e for _, t in good[i][2]) for i in real) / (sum(good[i][3] for i in real) / 60), 2) for e in EVENTS})
    pairs = []
    for i in good:
        if key[i]["kind"] == "control":
            t = load_gen_track(key[i]["track"])
            y = t.lab[:, COL["reg"]][:, REGS.index("tension")] / 255
            n = min(len(good[i][1]), int(len(y) / FPS / STEP))
            ev = [(f / FPS, e) for k, e in enumerate(EVENTS) for f in np.nonzero(t.imp[k])[0]]
            pairs.append((y[(np.arange(n) * STEP * FPS).astype(int)], ev, good[i][1][:n], good[i][2], good[i][3]))
    if pairs:
        compare("hidden controls (exact labels = reference)", pairs)
    first = {key[i]["track"]: i for i in real}
    rep = [(first[key[i]["track"]], i) for i in good if key[i]["kind"] == "repeat" and key[i]["track"] in first]
    if rep:
        compare("same song twice (first = reference)", [(good[a][1], good[a][2], good[b][1], good[b][2], good[a][3]) for a, b in rep])
    thr = json.loads((REAL.parent / "runs" / args.run / "thresholds_real.json").read_text())
    pairs, folder = [], REAL / "pred" / args.run
    names = {p.stem.split("-")[-1].lstrip("0"): p for p in folder.glob("fma*.npz")}
    for i in real:
        p = names.get(key[i]["track"].lstrip("0"))
        if p is None:
            continue
        with np.load(p) as z:
            q = z["prob"].astype(np.float32) / 255
        y = q[CHANNELS.index("tension")]
        n = min(len(good[i][1]), int(len(y) / FPS / STEP))
        ev = [(f / FPS, e) for e in EVENTS for f in stream_events(q[CHANNELS.index(e)], thr[e])[0]]
        pairs.append((good[i][1][:n], good[i][2], y[(np.arange(n) * STEP * FPS).astype(int)], ev, good[i][3]))
    if pairs:
        compare(f"{args.run} against the listener on real songs (listener = reference)", pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
