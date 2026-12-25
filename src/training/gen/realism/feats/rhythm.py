"""Rhythm statistics: tempo, onset positions in the bar, syncopation, pattern
variation (mel view "m." and high-res audio view "a."), onset density / accents."""

from __future__ import annotations

import numpy as np

from gen.realism.feats.common import (
    active, has_grid, locate, memo, metrical_weights, norm_hist, onsets, pos_strength, syncopation,
)
from gen.realism.feats.registry import register
from gen.realism.frontend import BAND_NAMES
from gen.realism.trackdata import TrackData

# ── Tempo ────────────────────────────────────────────────────────────────────


@register("tempo", segment=False)
def tempo(td: TrackData) -> dict:
    """Tempo (BPM), bar-level tempo drift (CV of bar tempi) and beat jitter
    (std of successive inter-beat-interval differences / median IBI)."""
    b = td.beats
    if b is None or len(b) < 8:
        return {}
    ibi = np.diff(b)
    med = float(np.median(ibi))
    ok = ibi[(ibi > 0.5 * med) & (ibi < 1.5 * med)]
    # Tempo from 8-beat spans (finer than single, possibly quantised, IBIs).
    span = (b[8:] - b[:-8]) / 8.0 if len(b) > 12 else ibi
    out = {"m.tempo.bpm": 60.0 / float(np.median(span)), "m.tempo.jitter": float(np.std(np.diff(ok)) / med) if len(ok) > 3 else None}
    if has_grid(td):
        g = td.grid
        bar_bpm = 60.0 * g.bpb / (g.bar_t1 - g.bar_t0)
        out["m.tempo.drift"] = float(np.std(bar_bpm) / np.median(bar_bpm))
    return out


# ── Bar-position histograms + syncopation + variation ────────────────────────


def _positions(td: TrackData, view: str) -> dict:
    """Bar-position histograms (16 or 12 bins), syncopation and bar variation."""
    if not has_grid(td):
        return {}
    g = td.grid
    s = pos_strength(td, view)
    a = active(td, view)
    out: dict = {}
    if g.P in (12, 16):
        for bi, name in enumerate(BAND_NAMES):
            out[f"{view}.pos{g.P}.{name}"] = norm_hist(s[:, :, bi].mean(axis=0))
    w = metrical_weights(g.bpb, g.tpb)
    for bi, name in enumerate(BAND_NAMES):
        vals = [syncopation(a[k, :, bi], w) for k in range(len(a))]
        vals = [v for v in vals if np.isfinite(v)]
        out[f"{view}.sync.{name}"] = float(np.mean(vals)) if vals else None
    flat = a.reshape(len(a), -1)
    ham = (flat[1:] != flat[:-1]).mean(axis=1)
    out[f"{view}.var.bar_change"] = float((ham > 0).mean())
    out[f"{view}.var.hamming"] = float(ham.mean())
    return out


@register("pos_mel")
def pos_mel(td: TrackData) -> dict:
    """Mel-view onset positions / syncopation / variation (Harmonix-comparable)."""
    return _positions(td, "m")


@register("pos_audio", needs=("hr",))
def pos_audio(td: TrackData) -> dict:
    """High-res onset positions / syncopation / variation (audio only)."""
    return _positions(td, "a")


# ── Onset density and accents ────────────────────────────────────────────────


def located_onsets(td: TrackData):
    """Per band: (times, heights, bar, pos, dev) of onsets inside regular bars."""

    def calc():
        res = []
        for t, h in onsets(td):
            bar, pos, dev = locate(td, t)
            k = bar >= 0
            res.append((t[k], h[k], bar[k], pos[k], dev[k]))
        return res

    return memo(td, "located_onsets", calc)


@register("density", needs=("hr",))
def density(td: TrackData) -> dict:
    """Onsets per beat per band, bar-to-bar CV of the onset count and the CV of
    onset peak heights per band (accent / velocity spread)."""
    if not has_grid(td):
        return {}
    g = td.grid
    lo = located_onsets(td)
    out: dict = {}
    total = np.zeros(g.n_bars)
    for (t, h, bar, _, _), name in zip(lo, BAND_NAMES):
        out[f"a.density.{name}"] = len(t) / (g.n_bars * g.bpb)
        total += np.bincount(bar, minlength=g.n_bars)
        if len(h) >= 8:
            out[f"a.accent.{name}"] = float(np.std(h) / (np.mean(h) + 1e-9))
    out["a.density.bar_cv"] = float(np.std(total) / (np.mean(total) + 1e-9))
    return out
