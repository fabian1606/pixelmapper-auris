"""When is a stem part of the music? Audible frames -> stretches of playing -> joins and drop-outs.

Rules (all lengths in bars of the song, checked against generated tracks with known answers, see README):
1. A stem sounds from `ON_DB` below its own loud level on and stays "sounding" down to `OFF_DB`, so decays do not
   flicker. It is heard while it also holds at least `BAND_SHARE` of the power of some frequency band. Being masked
   by louder parts does not end a stretch of playing, but a stretch counts only if it is heard at some point, and
   it begins as a join (ends as a drop-out) only if it is heard within a bar and a half of that moment (joins.py).
2. Pauses shorter than the stem's own breathing are not drop-outs: `GAP_BARS` for instruments, `VOCAL_GAP_BARS`
   for voices and winds / solo parts, 1.3 x its usual pause for parts that are silent more than they play (a stab every four bars), and
   only `DENSE_GAP_BARS` for parts that otherwise play without pauses (a riff that stops for one bar is heard).
3. A stretch shorter than `MIN_LEN_BARS` (drums: `MIN_LEN_DRUMS`, a cymbal rings that long) is a one-off, neither a
   join nor a drop-out. Effects (risers, sweeps, noises; group "fx") only count from `MIN_LEN_FX` on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from gen.multitrack.stem_features import FPS_S

ON_DB = 22.0
OFF_DB = 24.0
BAND_SHARE = 0.10
BAND_RANGE_DB = 45.0  # a band this far below the song's loudest band does not make anything audible
GAP_BARS = 1.6
VOCAL_GAP_BARS = 3.1
DENSE_GAP_BARS = 0.85
DENSE_PAUSE_EVERY = 12.0  # dense = at most one pause of a quarter bar or more per so many bars of playing
MIN_LEN_BARS = 1.5
MIN_LEN_DRUMS = 2.6
MIN_LEN_FX = 8.0
PHRASED = ("vocals", "lead")  # breathe between phrases
MAX_GAP_BARS = 8.0
MIN_GAP_S = 1.6  # fast songs / doubled tempo: a shorter silence is not heard as "it dropped out"
MIN_BAR_S = 1.2
HIT_S = 0.12  # sounds ring on a little: hits closer than this belong together


@dataclass
class Grid:
    """Beats and bars of a song (seconds)."""

    beats: np.ndarray
    bars: np.ndarray  # start of every bar
    bar_s: float  # typical bar length
    beat_s: float
    tracked: bool = True  # False: no usable downbeats, bars are a regular raster

    def bar_at(self, t: float) -> int:
        """Index of the bar that contains t."""
        return int(np.clip(np.searchsorted(self.bars, t + 1e-6) - 1, 0, len(self.bars) - 1))

    def nearest_bar(self, t: float) -> float:
        """Start time of the bar line nearest to t."""
        return float(self.bars[np.abs(self.bars - t).argmin()])


def make_grid(beats: np.ndarray, downbeats: np.ndarray, dur: float) -> Grid:
    """Bars from tracked downbeats: missed ones are filled in, doubled ones removed, extended to both ends."""
    beats, down = np.asarray(beats, float), np.asarray(downbeats, float)
    if len(down) < 8 or len(beats) < 24:
        return Grid(beats, np.arange(0, dur, 2.0), 2.0, 0.5, False)
    bar = float(np.median(np.diff(down)))
    if bar < MIN_BAR_S:  # over 200 bpm in 4/4: the tracker counts double or half bars, two of them are a bar
        down = down[::2]
        bar = float(np.median(np.diff(down)))
    beat = float(np.median(np.diff(beats)))
    keep = [down[0]]
    for d in down[1:]:
        gap = d - keep[-1]
        if gap < 0.6 * bar:
            continue
        n = int(round(gap / bar))
        if n > 1:  # missed downbeats: equal parts, moved onto the nearest tracked beat
            for t in keep[-1] + gap * np.arange(1, n) / n:
                b = beats[np.abs(beats - t).argmin()]
                keep.append(float(b) if abs(b - t) < 0.6 * beat else float(t))
        keep.append(float(d))
    while keep[0] > 0.6 * bar:
        keep.insert(0, keep[0] - bar)
    while keep[-1] + bar < dur:
        keep.append(keep[-1] + bar)
    return Grid(beats, np.array(keep), bar, beat)


@dataclass
class Part:
    """The playing of one stem."""

    stem: int
    audible: np.ndarray  # (T,) bool: sounds (own level)
    heard: np.ndarray  # (T,) bool: not masked by the other stems
    spans: list[tuple[int, int]] = field(default_factory=list)  # stretches of playing in frames, end exclusive
    gap_bars: float = GAP_BARS


def runs(x: np.ndarray) -> np.ndarray:
    """Boolean array -> (n, 2) start / end (exclusive) of its True runs."""
    d = np.diff(np.concatenate([[0], x.astype(np.int8), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]], axis=1)


def audible_frames(rms: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, T) dB and (n, T, B) dB -> (sounds, heard), both (n, T) bool, rule 1 above."""
    k = max(1, int(HIT_S * FPS_S))
    lev = maximum_filter1d(rms.astype(np.float32), k, axis=1)
    p = uniform_filter1d(10 ** (band.astype(np.float32) / 10), int(0.2 * FPS_S), axis=1)
    tot = p.sum(0)
    ref_band = np.quantile(tot, 0.95, axis=0)
    relevant = tot > np.maximum(ref_band.max() * 10 ** (-BAND_RANGE_DB / 10), 1e-9)[None]
    share = np.where(relevant[None], p / np.maximum(tot[None], 1e-12), 0).max(2)
    song = np.quantile(10 * np.log10((10 ** (rms.astype(np.float32) / 10)).sum(0) + 1e-10), 0.9)
    sounds, heard = np.zeros(rms.shape, bool), np.zeros(rms.shape, bool)
    for i in range(len(rms)):
        on = lev[i][lev[i] > -75]
        if len(on) < FPS_S:
            continue
        ref = float(np.quantile(on, 0.95))
        if ref < song - 40:  # never audible in this song
            continue
        strong = lev[i] > ref - ON_DB
        for a, b in runs(lev[i] > ref - OFF_DB):
            if strong[a:b].any():
                sounds[i, a + int(np.argmax(strong[a:b])) : b] = True  # starts when really there, may decay
        heard[i] = strong & (share[i] > BAND_SHARE)
    return sounds, heard


def spans_of(aud: np.ndarray, grid: Grid, group: str) -> tuple[list[tuple[int, int]], float]:
    """Audible frames of one stem -> stretches of playing (rules 2 and 3) and the pause that was tolerated."""
    r = runs(aud)
    if not len(r):
        return [], GAP_BARS
    bar = grid.bar_s * FPS_S

    def merge(rs: np.ndarray, tol: float, floor: float = 0.0) -> np.ndarray:
        """Joins runs whose pause is at most `tol` bars."""
        out = [list(rs[0])]
        for a, b in rs[1:]:
            if a - out[-1][1] <= max(tol * bar, floor):
                out[-1][1] = b
            else:
                out.append([a, b])
        return np.array(out)

    tol = VOCAL_GAP_BARS if group in PHRASED else GAP_BARS
    fine = merge(r, 0.5)
    gaps = (fine[1:, 0] - fine[:-1, 1]) / bar
    lens = (fine[:, 1] - fine[:, 0]) / bar
    usual = gaps[gaps <= MAX_GAP_BARS]
    if len(usual) >= 4 and np.median(lens) < np.median(usual):  # silent more than it plays
        tol = float(np.clip(1.3 * np.median(usual), tol, MAX_GAP_BARS))
    elif group not in PHRASED:
        small = merge(r, 0.25)
        pauses = (small[1:, 0] - small[:-1, 1]) / bar
        if (small[:, 1] - small[:, 0]).sum() / bar >= DENSE_PAUSE_EVERY * max((pauses <= MAX_GAP_BARS).sum(), 1):
            tol = DENSE_GAP_BARS
    m = merge(r, tol, MIN_GAP_S * FPS_S)
    need = {"drums": MIN_LEN_DRUMS, "fx": MIN_LEN_FX}.get(group, MIN_LEN_BARS)
    return [(int(a), int(b)) for a, b in m if b - a >= need * bar], tol


def parts(feat: dict, grid: Grid) -> list[Part]:
    """All stems of a song."""
    sounds, heard = audible_frames(feat["rms"], feat["band"])
    out = []
    for i in range(len(sounds)):
        s, tol = spans_of(sounds[i], grid, str(feat["groups"][i]))
        out.append(Part(i, sounds[i], heard[i], [(a, b) for a, b in s if heard[i, a:b].any()], tol))
    return out
