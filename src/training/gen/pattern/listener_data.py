"""Real songs with the listening model's annotations (astra_prep.py) as training / test tracks.

`load_listener()` -> (train, held-out) lists of PTrack with the label matrix of pattern_data.COL:
soft event targets, salience windows and Tension from the annotations, plus how far each mark can be trusted
(`trust`) and the suspense curve (long withholding without a build-up); every other column is unused
(finetune_listener.py masks it). The split is by song; songs of the user's blind test (review/split.json)
are always held out. Mel files are cached in pattern/external/mel/.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from gen.pattern.astra_prep import KEY, WORK
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, REGS
from gen.pattern.pattern_data import COL, N_ALL, PTrack
from gen.pattern.targets import salience_window, soft_events

import features  # noqa: E402  (train/features.py)

MEL = DATA / "external" / "mel"
SPLIT = DATA / "external" / "listener_split.json"  # {"held": [track ids]}: fixed on 2026-12-23 with the first 116 songs
HELD_OUT = 0.25  # share of songs per genre
# How often a mark of a given size is right, measured on the 28 hidden controls (exact labels) on 2026-12-23.
TRUST_SIZE = (0.3, 0.4, 0.5, 0.6, 0.75)
TRUST = {"switch": (0.05, 0.13, 0.25, 0.42, 0.68), "deviation": (0.5, 0.77, 0.79, 0.75, 0.75), "enter": (0.37, 0.40, 0.57, 0.76, 0.95),
         "leave": (0.40, 0.40, 0.65, 0.79, 0.80), "release": (0.43, 0.53, 0.64, 0.87, 0.93)}
TRUST_FRAMES = 11  # +- 0.5 s around a mark


def _mel(job: tuple[str, str]) -> None:
    """log1p mel of one song (level is irrelevant: the runs normalise it, agc.py)."""
    tid, path = job
    out = MEL / f"{tid}.npz"
    if not out.exists():
        x, sr = features.load_mono(path)
        p = features.audio_to_logmel(x, sr, log=False)
        lv = features.frame_levels(p)
        g = float(np.clip(-20 - lv[lv > features.AGC_SILENT_DB].mean(), -40, 60))
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, mel=np.log1p(p * 10 ** (g / 10)).astype(np.float16))
        os.replace(tmp, out)


def annotated(kind: str = "real") -> dict[str, dict]:
    """id -> {key entry, annotation} of finished songs of one kind."""
    key = json.loads(KEY.read_text())["key"]
    return {f.stem: {**key[f.stem], "ann": json.loads(f.read_text())} for f in sorted((WORK / "out").glob("s*.json")) if key[f.stem]["kind"] == kind}


def tension_of(d: dict, t: np.ndarray) -> np.ndarray:
    """Tension at times t (s)."""
    if "tension_points" in d:
        p = np.asarray(d["tension_points"], float)
        return np.interp(t, p[:, 0], p[:, 1])
    y = np.asarray(d["tension"], float)
    return np.interp(t, np.arange(len(y)) * 0.5, y)


def trust(kind: str, size: float) -> float:
    """Training weight of a mark, 0.2 .. 1 (not 0: the controls are generated tracks, real music may differ)."""
    return 0.2 + 0.8 * float(np.interp(size, TRUST_SIZE, TRUST[kind]))


def to_track(tid: str, genre: str, d: dict) -> PTrack:
    """Annotation + cached mel -> PTrack."""
    with np.load(MEL / f"{tid}.npz") as z:
        mel = z["mel"]
    n = mel.shape[0]
    imp = np.zeros((len(EVENTS), n), np.uint8)
    end = n / FPS
    sure = np.full((n, len(EVENTS)), 255, np.uint8)  # where nothing is marked: 1
    for e in sorted(d["events"], key=lambda e: e.get("size", 0.5)):  # big marks last: they win over small neighbours
        # Applause, speech and fade-outs in the last seconds are not musical changes.
        if e["type"] in EVENTS and e["t"] < end - 3:
            f, k = min(int(round(e["t"] * FPS)), n - 1), EVENTS.index(e["type"])
            imp[k, f] = max(imp[k, f], max(1, int(255 * float(e.get("size", 0.5)))))
            sure[max(f - TRUST_FRAMES, 0) : f + TRUST_FRAMES + 1, k] = round(255 * trust(e["type"], float(e.get("size", 0.5))))
    lab = np.zeros((n, N_ALL), np.uint8)
    lab[:, COL["trust"]] = sure
    if d.get("anticipation_points"):  # songs annotated before 2026-12-23 08:00 do not have it: unknown, not zero
        p = np.asarray(d["anticipation_points"], float)
        lab[:, COL["suspense"]] = np.round(255 * np.clip(np.interp(np.arange(n) / FPS, p[:, 0], p[:, 1]), 0, 1)).astype(np.uint8)
        lab[:, COL["suspense_known"]] = 1
    lab[:, COL["soft"]] = soft_events(imp).T
    lab[:, COL["salw"]] = salience_window(imp).T
    lab[:, COL["reg"].start + REGS.index("tension")] = np.round(255 * np.clip(tension_of(d, np.arange(n) / FPS), 0, 1)).astype(np.uint8)
    return PTrack(tid, mel, lab, False, imp, genre)


def load_listener(workers: int = 4) -> tuple[list[PTrack], list[PTrack]]:
    """(training songs, held-out songs)."""
    MEL.mkdir(parents=True, exist_ok=True)
    rows = list(annotated().values())
    todo = [(r["track"], r["path"]) for r in rows if not (MEL / f"{r['track']}.npz").exists()]
    with ThreadPoolExecutor(workers) as pool:  # threads: a process pool dead-locked here on macOS
        list(pool.map(_mel, todo))
    split = json.loads((DATA / "review" / "split.json").read_text())
    blind = {x.split("-")[-1].lstrip("0") for x in json.dumps(split.get("test", split)).replace('"', " ").replace(",", " ").split() if "fma-" in x}
    train, held = [], []
    frozen = json.loads(SPLIT.read_text())["held"] if SPLIT.exists() else None
    if frozen is not None:  # songs annotated later all go to training, except blind-test songs
        for r in rows:
            out = r["track"] in frozen or r["track"].lstrip("0") in blind
            (held if out else train).append(to_track(r["track"], r["genre"], r["ann"]))
        return train, held
    for g in sorted({r["genre"] for r in rows}):
        mine = sorted((r for r in rows if r["genre"] == g), key=lambda r: r["track"])
        random.Random(3).shuffle(mine)
        mine.sort(key=lambda r: r["track"].lstrip("0") not in blind)  # blind-test songs first = held out
        k = max(round(HELD_OUT * len(mine)), sum(r["track"].lstrip("0") in blind for r in mine))
        for i, r in enumerate(mine):
            (held if i < k else train).append(to_track(r["track"], g, r["ann"]))
    return train, held


assert "tension" in CHANNELS


def main() -> int:
    """Builds the mel cache and prints the split and the timing error on the hidden controls."""
    from gen.pattern.pattern_data import load_gen_track

    train, held = load_listener()
    print(f"[listener] {len(train)} training songs, {len(held)} held out")
    for e in EVENTS:
        d = []
        for r in annotated("control").values():
            ref = np.nonzero(load_gen_track(r["track"]).imp[EVENTS.index(e)])[0] / FPS
            for x in r["ann"]["events"]:
                if x["type"] == e and len(ref):
                    k = ref - x["t"]
                    k = k[np.abs(k).argmin()]
                    if abs(k) < 2:
                        d.append(k)
        print(f"   {e:10s} n {len(d):3d}, true minus annotated: median {np.median(d):+.2f} s, within 0.15 s {np.mean(np.abs(d) < 0.15):.0%}, 0.3 s {np.mean(np.abs(d) < 0.3):.0%}, 0.6 s {np.mean(np.abs(d) < 0.6):.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
