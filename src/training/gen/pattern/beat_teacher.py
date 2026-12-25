"""Beats and bar starts of the annotated real songs from Beat This (offline model, sees the future).

Only a teacher for training (train_grid.py); the live analysis never uses it. Writes pattern/external/beats/<track>.npz
(`beats`, `downbeats` in seconds, `agree`). Its plain output sets extra bar starts in steady music (only 205 of 560 songs
usable), so the grid comes from its second decoder (madmom's DBN: bars of a constant length); `agree` = how well the plain
output confirms it (beats F, share of the bar starts), and `load_beat_songs` keeps songs where both say the same.

Usage (repo root): $PY src/training/gen/pattern/beat_teacher.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
import time

import numpy as np

from gen.pattern.common import DATA, FPS, GRID
from gen.pattern.listener_data import MEL, SPLIT, annotated
from gen.pattern.pattern_data import N_COLS, PTrack

import features  # noqa: E402  (train/features.py)

BEATS = DATA / "external" / "beats"


def steady(beats: np.ndarray, downs: np.ndarray) -> bool:
    """A usable grid: enough beats, few tempo jumps, bars of a constant length."""
    if len(beats) < 60 or len(downs) < 12:
        return False
    d = np.diff(beats)
    per_bar = np.diff(np.searchsorted(beats, downs - 0.02))
    return bool(np.mean(np.abs(d / np.median(d) - 1) < 0.12) > 0.9 and np.mean(per_bar == np.bincount(per_bar).argmax()) > 0.85)


def confirmed(beats: np.ndarray, downs: np.ndarray, raw_beats: np.ndarray, raw_downs: np.ndarray, tol: float = 0.07) -> tuple[float, float]:
    """(F of the beats against the plain output, share of the bar starts it has too)."""
    if not min(len(beats), len(downs), len(raw_beats), len(raw_downs)):
        return 0.0, 0.0
    near = lambda a, b: sum(np.abs(b - x).min() < tol for x in a)  # noqa: E731
    return 2 * near(beats, raw_beats) / (len(beats) + len(raw_beats)), near(downs, raw_downs) / len(downs)


def load_beat_songs() -> tuple[list[PTrack], list[PTrack]]:
    """(training, held-out) songs with beat and downbeat labels only (section boundaries are unknown there)."""
    frozen = {x.lstrip("0") for x in json.loads(SPLIT.read_text())["held"]}
    train, held = [], []
    for r in annotated().values():
        path = BEATS / f"{r['track']}.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            beats, downs, agree = z["beats"], z["downbeats"], z["agree"]
        if not steady(beats, downs) or agree[0] < 0.9 or agree[1] < 0.85:
            continue
        with np.load(MEL / f"{r['track']}.npz") as z:
            mel = z["mel"]
        lab = np.zeros((len(mel), N_COLS), np.uint8)
        for name, times in (("beat", beats), ("downbeat", downs)):
            f = np.round(times * FPS).astype(int)
            lab[f[f < len(mel)], GRID.index(name)] = 1
        (held if r["track"].lstrip("0") in frozen else train).append(PTrack(r["track"], mel, lab, False, genre=r["genre"]))
    return train, held


def main() -> int:
    """Runs the teacher over every annotated song that has no beats yet."""
    import torch
    from beat_this.inference import Audio2Beats, Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    BEATS.mkdir(parents=True, exist_ok=True)
    todo = [r for r in annotated().values() if not (BEATS / f"{r['track']}.npz").exists()]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, t0 = Audio2Beats(checkpoint_path="final0", device=dev, dbn=True), time.time()
    plain = Postprocessor(type="minimal")
    for i, r in enumerate(todo, 1):
        x, sr = features.load_mono(r["path"])
        b, d = (v.float().cpu() for v in Audio2Frames.__call__(model, x.astype(np.float32), sr))  # the decoders need float64: CPU
        beats, downs = map(np.asarray, model.frames2beats(b, d))
        agree = confirmed(beats, downs, *map(np.asarray, plain(b, d)))
        tmp = BEATS / f"{r['track']}.tmp.npz"
        np.savez(tmp, beats=np.asarray(beats, np.float64), downbeats=np.asarray(downs, np.float64), agree=np.asarray(agree))
        os.replace(tmp, BEATS / f"{r['track']}.npz")
        if i % 50 == 0 or i == len(todo):
            print(f"[beats] {i}/{len(todo)}, {(time.time() - t0) / i:.1f} s per song", flush=True)
    train, held = load_beat_songs()
    print(f"[beats] usable: {len(train)} training songs, {len(held)} held out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
