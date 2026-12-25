"""Tiny synthetic fixture set in the generator's track layout, to test the
probe pipeline before real generated tracks exist.

Each track: 4/4 click track (kick-like thump on every beat, extra high click
on downbeats), sections of 8 bars whose background (filtered noise pad +
hi-hat density) changes at every section start, exact labels.
Writes `<out>/<genre>_<seed 9 digits>/{mix.flac, labels.json, frames_hx.npz}`.

Usage: $PY src/training/gen/probe/make_fixture.py --n 12
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

from gen.probe.common import FIXTURE, FPS
from gen.probe.gen_labels import impulses

SR = 44100
GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")


def _thump(sr: int, freq: float, dur: float, decay: float) -> np.ndarray:
    """Decaying sine burst with a pitch drop (kick-like click)."""
    t = np.arange(int(dur * sr)) / sr
    f = freq * (1 + 2 * np.exp(-t * 40))
    return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * decay)


def make_track(seed: int, genre: str, n_sections: int = 5) -> tuple[np.ndarray, dict]:
    """(stereo audio (N, 2), labels dict) of one fixture track."""
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(85, 175))
    beat = 60.0 / bpm
    offset = float(rng.uniform(0.2, 1.0))  # silence / pickup before the first beat
    n_beats = n_sections * 8 * 4
    dur = offset + n_beats * beat + 1.0
    n = int(dur * SR)
    y = np.zeros(n)
    beats = offset + beat * np.arange(n_beats)
    downs = beats[::4]
    kick, click = _thump(SR, 55, 0.25, 18), _thump(SR, 1800, 0.03, 120)
    for i, t in enumerate(beats):
        s = int(t * SR)
        seg = kick[: n - s]
        y[s : s + len(seg)] += 0.6 * seg
        if i % 4 == 0:
            y[s : s + len(click[: n - s])] += 0.3 * click[: n - s]
    # Sections: a noise pad with a new filter / level per section.
    sec_starts = downs[::8]
    sections = []
    for k, t0 in enumerate(sec_starts):
        t1 = sec_starts[k + 1] if k + 1 < len(sec_starts) else dur
        a, b = int(t0 * SR), int(t1 * SR)
        lo, hi = sorted(rng.uniform(200, 6000, 2))
        bb, aa = butter(2, [lo / (SR / 2), max(hi, lo + 300) / (SR / 2)], btype="band")
        y[a:b] += float(rng.uniform(0.02, 0.15)) * lfilter(bb, aa, rng.standard_normal(b - a))
        sections.append({"start": float(t0), "end": float(t1), "label": ["intro", "verse", "chorus", "break", "outro"][k % 5]})
    y = 0.9 * y / np.max(np.abs(y))
    stereo = np.stack([y, y], axis=1)
    labels = {"schema": "pmgen-labels/1 (fixture)", "genre": genre, "bpm": bpm, "duration_s": dur,
              "beat_times": beats.tolist(), "downbeat_times": downs.tolist(), "sections": sections}
    return stereo, labels


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(FIXTURE / "tracks"))
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        genre = GENRES[i % len(GENRES)]
        seed = 900_000_000 + i
        d = out / f"{genre}_{seed:09d}"
        if (d / "labels.json").exists():
            continue
        d.mkdir(exist_ok=True)
        audio, lab = make_track(seed, genre)
        sf.write(d / "mix.flac", audio, SR, subtype="PCM_24")
        # frames_hx.npz like the generator (T = 1 + n_22050 // 1024).
        t = 1 + int(round(len(audio) * 22050 / SR)) // 1024
        bnd = np.array([s["start"] for s in lab["sections"]])  # all starts > 0 (Harmonix rule)
        np.savez(d / "frames_hx.npz", beat=impulses(np.array(lab["beat_times"]), t),
                 downbeat=impulses(np.array(lab["downbeat_times"]), t), boundary=impulses(bnd, t), fps=FPS)
        (d / "labels.json").write_text(json.dumps(lab))
    print(f"[fixture] {args.n} tracks in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
