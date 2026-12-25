"""Where does the model go wrong on real music, and which songs would teach it most?

1. `prepare`: mel and predictions of every real song of the listener key (annotated or not).
2. `errors`: every annotated event is described by its musical situation (computed from the audio: loudness change,
   drums / low end present, how much the sound changes, position, other events at the same time) and marked found or
   missed; the same for the model's own events (right / false alarm) and for Tension.
3. `choose`: ranks the songs not annotated yet by how much of the badly handled situations they contain and rewrites
   the small batches (astra-labels/small/) in that order, genres kept in balance.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/listener_errors.py prepare|errors|choose [--run v4.1]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

from gen.pattern.astra_prep import KEY, WORK
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, RUNS
from gen.pattern.decode import stream_events
from gen.pattern.listener_data import MEL, _mel, annotated, load_listener, tension_of

PRED = DATA / "external" / "pred"
TOL = 1.0


def songs() -> dict[str, dict]:
    """track id -> key entry of every real song."""
    return {v["track"]: v for v in json.loads(KEY.read_text())["key"].values() if v["kind"] == "real"}


def prepare(run: str) -> None:
    """Mels (CPU) and predictions of all songs; resumable."""
    import torch

    from gen.pattern.agc import agc_logmel
    from gen.pattern.pattern_model import load_checkpoint, probabilities

    MEL.mkdir(parents=True, exist_ok=True)
    todo = [(t, r["path"]) for t, r in songs().items() if not (MEL / f"{t}.npz").exists()]
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(_mel, todo), 1):
            if i % 50 == 0:
                print(f"[errors] mel {i}/{len(todo)}", flush=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_checkpoint(str(RUNS / run / "final.pt"), dev)
    out = PRED / run
    out.mkdir(parents=True, exist_ok=True)
    for t in songs():
        if not (out / f"{t}.npz").exists():
            with np.load(MEL / f"{t}.npz") as z:
                m = agc_logmel(z["mel"])
            with torch.no_grad():
                p = probabilities(model(torch.from_numpy(np.pad(m, ((0, -len(m) % 8), (0, 0))))[None].to(dev)))[0].cpu().numpy()[:, : len(m)]
            np.savez_compressed(out / f"{t}.npz", prob=np.round(p * 255).astype(np.uint8))
    print(f"[errors] predictions of {run}: {len(list(out.glob('*.npz')))} songs")


class Song:
    """Audio measures of one song for describing situations."""

    def __init__(self, track: str, run: str) -> None:
        with np.load(MEL / f"{track}.npz") as z:
            self.p = np.expm1(z["mel"].astype(np.float32))
        with np.load(PRED / run / f"{track}.npz") as z:
            self.prob = z["prob"].astype(np.float32) / 255
        self.n = min(len(self.p), self.prob.shape[1])
        self.dur = self.n / FPS
        lv = self.p[: self.n].mean(1)
        self.loud = float(np.percentile(lv, 90))
        c = np.log1p(self.p[: self.n] / self.loud * 100)
        self.c = c
        flux = np.maximum(np.diff(c, axis=0, prepend=c[:1]), 0)
        self.hits = flux[:, 20:].mean(1)  # percussive onsets above the bass
        self.kick = flux[:, :8].mean(1)
        self.hit_ref, self.kick_ref = np.percentile(self.hits, 80), np.percentile(self.kick, 80)

    def situation(self, t: float) -> dict[str, float | bool]:
        """What the music does around time t (2 s before / after)."""
        f, w = int(t * FPS), int(2 * FPS)
        a, b = slice(max(0, f - w), max(1, f)), slice(min(f, self.n - 2), min(self.n, f + w))
        pa, pb = self.p[a].mean() + 1e-9, self.p[b].mean() + 1e-9
        ca, cb = self.c[a].mean(0), self.c[b].mean(0)
        d_db = float(10 * np.log10(pb / pa))
        change = 1 - float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-9))
        drums = lambda s: np.percentile(self.hits[s], 85) > 0.45 * self.hit_ref or np.percentile(self.kick[s], 85) > 0.45 * self.kick_ref  # noqa: E731
        return {"d_db": d_db, "change": change, "drums_before": bool(drums(a)), "drums_after": bool(drums(b)),
                "quiet": bool(min(pa, pb) < 0.12 * self.loud), "pos": t / self.dur}


def tags(s: dict, sizes: list[float]) -> list[str]:
    """Situation -> readable groups."""
    d = abs(s["d_db"])
    out = ["all", "loudness step >= 3 dB" if d >= 3 else "small step 1-3 dB" if d >= 1 else "no loudness change (< 1 dB)",
           "sound hardly changes" if s["change"] < 0.01 else "sound changes somewhat" if s["change"] < 0.05 else "sound changes a lot",
           "no drums around it" if not s["drums_before"] and not s["drums_after"] else "drums start" if not s["drums_before"] else "drums stop" if not s["drums_after"] else "drums run through",
           "first fifth" if s["pos"] < 0.2 else "last fifth" if s["pos"] > 0.8 else "middle"]
    if s["quiet"]:
        out.append("quiet passage")
    out.append("several things at once" if len(sizes) > 1 else "single event")
    return out


def match(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which references / detections have a partner within TOL (one-to-one)."""
    a, b = np.zeros(len(ref), bool), np.zeros(len(est), bool)
    if len(ref) and len(est):
        m = np.abs(np.subtract.outer(ref, est)) <= TOL
        r, c = linear_sum_assignment(-m.astype(float))
        ok = m[r, c]
        a[r[ok]], b[c[ok]] = True, True
    return a, b


def errors(run: str) -> dict:
    """Tables of missed / false events per situation; returns the miss rates."""
    thr = json.loads((RUNS / run / "thresholds_real.json").read_text())
    _, held = load_listener()
    heldout = {t.name for t in held}
    trained = "listener" in json.loads((RUNS / run / "config.json").read_text())
    rows, false, ten = [], [], []
    for r in annotated().values():
        if trained and r["track"] not in heldout:
            continue  # the run has learned these songs
        s = Song(r["track"], run)
        ev = [e for e in r["ann"]["events"] if e["type"] in EVENTS and e["t"] < s.dur - 3]
        est = {e: stream_events(s.prob[CHANNELS.index(e)], thr[e])[0] / FPS for e in EVENTS}
        every = np.sort(np.concatenate(list(est.values())))
        for e in EVENTS:
            ref = np.array([x["t"] for x in ev if x["type"] == e])
            a, b = match(ref, est[e])
            any_near = np.array([len(every) > 0 and np.abs(every - t).min() <= TOL for t in ref], bool)
            for t, ok, near in zip(ref, a, any_near):
                at = [x["size"] for x in ev if abs(x["t"] - t) < 0.6]
                top = float(s.prob[CHANNELS.index(e), max(0, int((t - 1) * FPS)) : int((t + 1) * FPS) + 1].max(initial=0))
                rows.append((e, r["genre"], bool(ok), bool(near), top, tags(s.situation(t), at)))
            for t, ok in zip(est[e], b):
                near = any(abs(x["t"] - t) <= TOL for x in ev)
                false.append((e, r["genre"], bool(ok), near, tags(s.situation(t), [1.0])))
        t = np.arange(0, s.dur - 1, 0.5)
        y, p = tension_of(r["ann"], t), s.prob[CHANNELS.index("tension")][(t * FPS).astype(int)]
        for k in range(8, len(t) - 4, 4):
            sit = s.situation(t[k])
            ten.append((r["genre"], y[k], p[k], y[k] - y[k - 8], sit))
    res: dict = {}
    print(f"\n## {run}: missed events (share of the listener's events without a detection of that type within 1 s; 'any' = no event of any type)")
    for e in EVENTS:
        mine = [x for x in rows if x[0] == e]
        print(f"\n{e}: {len(mine)} events, missed {1 - np.mean([x[2] for x in mine]):.0%}, nothing at all near {1 - np.mean([x[3] for x in mine]):.0%}, "
              f"median detector value at a miss {np.median([x[4] for x in mine if not x[2]]):.2f}")
        for g in sorted({t for x in mine for t in x[5]} - {"all"}):
            sel = [x for x in mine if g in x[5]]
            if len(sel) >= 12:
                miss = 1 - np.mean([x[2] for x in sel])
                res[f"{e}|{g}"] = (len(sel), float(miss))
                print(f"   {g:32s} n {len(sel):4d}  missed {miss:.0%}")
        print("   by genre:", ", ".join(f"{g} {1 - np.mean([x[2] for x in mine if x[1] == g]):.0%} of {sum(x[1] == g for x in mine)}" for g in sorted({x[1] for x in mine})))
    print("\n## model events without a partner of the same type ('empty' = the listener marks nothing at all near)")
    for e in EVENTS:
        mine = [x for x in false if x[0] == e]
        print(f"{e}: {len(mine)}, unmatched {1 - np.mean([x[2] for x in mine]):.0%}, empty {1 - np.mean([x[3] for x in mine]):.0%} | empty by situation:",
              ", ".join(f"{g} {1 - np.mean([x[3] for x in mine if g in x[4]]):.0%} ({sum(g in x[4] for x in mine)})" for g in ("loudness step >= 3 dB", "no loudness change (< 1 dB)", "no drums around it", "drums run through", "quiet passage", "first fifth")))
    y, p, dy = (np.array([x[k] for x in ten]) for k in (1, 2, 3))
    print(f"\n## Tension: listener > 0.4 in {np.mean(y > 0.4):.1%} of the time, model in {np.mean(p > 0.4):.1%}")
    hi, low = y > 0.4, y < 0.05
    print(f"   missed (listener > 0.4, model < 0.15): {np.mean(p[hi] < 0.15):.0%}; false (listener < 0.05, model > 0.3): {np.mean(p[low] > 0.3):.1%}")
    for name, f in (("no drums", lambda s: not s["drums_before"] and not s["drums_after"]), ("drums running", lambda s: s["drums_before"] and s["drums_after"]),
                    ("quiet passage", lambda s: s["quiet"]), ("getting louder > 1.5 dB", lambda s: s["d_db"] > 1.5), ("getting quieter > 1.5 dB", lambda s: s["d_db"] < -1.5), ("level flat", lambda s: abs(s["d_db"]) < 1)):
        m = np.array([bool(f(x[4])) for x in ten])
        print(f"   {name:26s} share of high listener tension {np.mean(m[hi]):.0%}, missed there {np.mean(p[hi & m] < 0.15) if (hi & m).any() else 0:.0%} | false-high there {np.mean(p[low & m] > 0.3) if (low & m).any() else 0:.1%}")
    for g in sorted({x[0] for x in ten}):
        m = np.array([x[0] == g for x in ten])
        print(f"   {g:7s} listener high {np.mean(hi[m]):.1%}, missed {np.mean(p[hi & m] < 0.15) if (hi & m).any() else 0:.0%}, false-high {np.mean(p[low & m] > 0.3):.1%}, r {np.corrcoef(y[m], p[m])[0, 1]:.2f}")
    return res


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prepare", "errors", "choose"])
    ap.add_argument("--run", default="v4.1")
    args = ap.parse_args()
    if args.what == "prepare":
        prepare(args.run)
    elif args.what == "errors":
        errors(args.run)
    else:
        from gen.pattern.listener_choose import choose

        choose(args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
