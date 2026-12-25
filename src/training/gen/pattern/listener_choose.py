"""Order of the songs the listening model hears next: those that contain most of what our model handles badly.

The error table (listener_errors.py, 116 songs, 2026-12-23) says: events that come without a loudness change are missed
2-3 x as often as loud ones (switch 85 % / enter 84 % / leave 82 % missed); pattern switches in hip-hop, pop and band;
drop-outs; Tension is far too low. Without annotations these moments are estimated from the audio itself:

    silent switch   a bar stops repeating the ones before it (repetition sensor of lag_model.py) at constant loudness
    drop-out        one frequency region falls silent for two bars or more while the rest plays on
    entry           one region comes in after two silent bars or more, loudness about the same
    unsure          the model's own switch / enter / leave detectors stay between 0.4 and their threshold

Per song: weighted count per minute. Songs are then taken genre by genre (hip-hop, pop, band twice as often as the club
genres, one song of the extra groups quiet / slowbuild / vocal in between) and written as batches of seven.
"""

from __future__ import annotations

import json
import random

import numpy as np

from gen.pattern.astra_prep import KEY, WORK
from gen.pattern.common import CHANNELS, FPS, RUNS
from gen.pattern.listener_data import MEL
from gen.pattern.listener_errors import PRED

ORDER = ("hiphop", "quiet", "pop", "band", "slowbuild", "house", "hiphop", "vocal", "pop", "techno", "band", "quiet", "dnb", "slowbuild")
BANDS = (slice(0, 8), slice(8, 24), slice(24, 48), slice(48, 72))  # sub/kick, bass/low mids, mids/voice, highs
WEIGHT = {"silent_switch": 1.0, "dropout": 1.2, "entry": 0.8, "unsure": 0.4}


def measures(track: str, run: str) -> dict[str, float]:
    """Estimated moments per minute of one song."""
    import torch

    from gen.pattern.agc import agc_logmel
    from gen.pattern.lag_model import LagFeatures

    with np.load(MEL / f"{track}.npz") as z:
        raw = z["mel"]
    m = agc_logmel(raw)
    p = np.expm1(raw.astype(np.float32))
    n = len(m) // 8 * 8
    minutes = n / FPS / 60
    sec = int(FPS)
    level = 10 * np.log10(np.convolve(p.mean(1), np.ones(2 * sec) / (2 * sec), "same") + 1e-6)
    step = np.abs(np.roll(level, -sec) - np.roll(level, sec))[:n]  # loudness change across each frame
    # Repetition: best similarity of the last ~bar to any earlier lag, and how suddenly it falls.
    sim = LagFeatures()(torch.from_numpy(m[:n])[None])[0].numpy()  # 4 x K x lags
    best = sim[[1, 3]].max(2).mean(0)  # 1.9 s windows
    fall = np.maximum(0, np.convolve(best, np.ones(6) / 6, "same") - np.roll(best, -5))
    flat = step[::8][: len(fall)] < 1.5
    out = {"silent_switch": peaks(fall * flat, 0.12, 8)}
    # Frequency regions that stop or start while the rest plays on.
    drop = entry = 0
    lv = np.stack([10 * np.log10(np.convolve(p[:n, b].mean(1), np.ones(sec) / sec, "same") + 1e-6) for b in BANDS])
    for b in lv:
        on = b > np.percentile(b, 85) - 14
        run_, state = 0, bool(on[0])
        for f in range(1, n):
            run_ += 1
            if on[f] != state:
                hold = on[f : f + 4 * sec]
                if run_ > 4 * sec and len(hold) == 4 * sec and (hold == on[f]).mean() > 0.9 and step[f] < 3:
                    drop, entry = drop + (not on[f]), entry + bool(on[f])
                    run_ = 0
                state = bool(on[f])
    out.update(dropout=drop, entry=entry)
    thr = json.loads((RUNS / run / "thresholds_real.json").read_text())
    with np.load(PRED / run / f"{track}.npz") as z:
        prob = z["prob"].astype(np.float32) / 255
    out["unsure"] = sum(peaks(np.where(prob[CHANNELS.index(e)] < thr[e], prob[CHANNELS.index(e)], 0), 0.4, 2 * sec) for e in ("switch", "enter", "leave"))
    return {k: v / minutes for k, v in out.items()}


def peaks(x: np.ndarray, thr: float, dist: int) -> int:
    """Number of local maxima above thr, at least `dist` apart."""
    c, last = 0, -dist
    for i in np.nonzero((x >= thr) & (x >= np.roll(x, 1)) & (x > np.roll(x, -1)))[0]:
        if i - last >= dist:
            c, last = c + 1, i
    return c


def choose(run: str) -> None:
    """Writes astra-labels/small/NN.json."""
    d = json.loads(KEY.read_text())
    key = d["key"]
    done = {f.stem for f in (WORK / "out").glob("s*.json")}
    todo = [i for i, v in key.items() if i not in done and v["kind"] == "real" and (PRED / run / f"{v['track']}.npz").exists()]
    meas = {i: measures(key[i]["track"], run) for i in todo}
    # Each measure as a rank within all songs, so no single one dominates.
    score = dict.fromkeys(todo, 0.0)
    for k, w in WEIGHT.items():
        v = np.array([meas[i][k] for i in todo])
        for i, r in zip(todo, v.argsort().argsort() / max(len(v) - 1, 1)):
            score[i] += w * float(r)
    pools = {g: sorted((i for i in todo if key[i]["genre"] == g), key=score.get) for g in set(ORDER)}
    order: list[str] = []
    while any(pools.values()):
        for g in ORDER:
            if pools[g]:
                order.append(pools[g].pop())
    # Hidden controls and repeats stay in: about one in eighteen each.
    rng = random.Random(21)
    extra = [i for i, v in key.items() if i not in done and v["kind"] != "real"]
    rng.shuffle(extra)
    for n, i in enumerate(extra):
        order.insert(min(len(order), 9 + n * 11), i)
    small = WORK / "small"
    for f in small.glob("*.json"):
        f.unlink()
    for k in range(0, len(order), 7):
        (small / f"{k // 7 + 1:02d}.json").write_text(json.dumps(order[k : k + 7]))
    top = [i for i in order[:140] if key[i]["kind"] == "real"]
    print(f"[choose] {len(todo)} songs left, {-(-len(order) // 7)} batches")
    for name, sel in (("first 20 batches", top), ("all", todo)):
        print(f"   {name}: " + ", ".join(f"{k} {np.mean([meas[i][k] for i in sel]):.2f}/min" for k in WEIGHT))
    print("   genres in the first 20 batches:", {g: sum(key[i]["genre"] == g for i in top) for g in sorted(set(ORDER))})
    (KEY.parent / "choose.json").write_text(json.dumps({i: {**key[i], **meas[i], "score": round(score[i], 3)} for i in todo}, indent=1))
