"""Shared, timbre-robust intermediate representations for the features.

All results are memoised on the TrackData instance (`_memo`), so features that
share a representation compute it once.

  pos_strength(td, view)  (n_bars, P, 5) onset strength per bar position and
                          band, divided by the band's track mean (pattern shape,
                          not level). view "m" = mel flux, "a" = high-res flux.
  pos_energy(td)          (n_bars, P, 5) band dB per position relative to the
                          band's 95th percentile (level-free).
  bar_vectors(td, view)   (n_bars, D) per-bar pattern vectors, each band
                          centred by its scalar mean and scaled by its std so
                          positional patterns stay (an exact loop -> identical
                          vectors -> cosine 1).
  onsets(td)              list per band of (times, heights) of high-res onsets.
  active(td, view)        (n_bars, P, 5) binary onset patterns.
  metrical_weights(P,..)  Longuet-Higgins & Lee style weights per position.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage
import scipy.signal

from gen.realism import frontend as fe
from gen.realism.trackdata import TrackData, window_mean

MIN_BARS = 4  # fewer regular bars -> bar statistics are skipped


def memo(td: TrackData, key: str, fn):
    """Computes fn() once per TrackData instance."""
    d = td.__dict__.setdefault("_memo", {})
    if key not in d:
        d[key] = fn()
    return d[key]


def has_grid(td: TrackData, min_bars: int = MIN_BARS) -> bool:
    """True when the track has a usable grid with enough regular bars."""
    return td.grid is not None and td.grid.n_bars >= min_bars


# ── Beat-synchronous matrices ────────────────────────────────────────────────


def pos_strength(td: TrackData, view: str) -> np.ndarray:
    """(n_bars, P, 5) per-band mean-normalised onset strength per position."""

    def calc():
        g = td.grid
        x, fps = (td.mflux, fe.MEL_FPS) if view == "m" else (td.hr, fe.HR_FPS)
        s = window_mean(x, fps, g.lo, g.hi)
        return s / (s.mean(axis=(0, 1), keepdims=True) + 1e-9)

    return memo(td, f"pos_strength_{view}", calc)


def pos_energy(td: TrackData) -> np.ndarray:
    """(n_bars, P, 5) band dB per position relative to the band's p95."""

    def calc():
        g = td.grid
        p = window_mean(10 ** (td.band_db.astype(np.float64) / 10), fe.MEL_FPS, g.lo, g.hi)
        db = 10 * np.log10(p + 1e-10)
        return np.maximum(db - np.percentile(db, 95, axis=(0, 1), keepdims=True), -40.0)

    return memo(td, "pos_energy", calc)


def bar_power_db(td: TrackData, layer: bool = False) -> np.ndarray:
    """(n_bars, G) dB of the mean power per bar (5 bands or 8 layer groups)."""

    def calc():
        g = td.grid
        src = td.layer_db if layer else td.band_db
        p = window_mean(10 ** (src.astype(np.float64) / 10), fe.MEL_FPS, g.bar_t0[:, None], g.bar_t1[:, None])[:, 0]
        return 10 * np.log10(p + 1e-10)

    return memo(td, f"bar_power_{layer}", calc)


def _band_scaled(x: np.ndarray) -> np.ndarray:
    """(n, P, B) -> (n, P*B): per band centred by its scalar mean, scaled by its std."""
    mu = x.mean(axis=(0, 1), keepdims=True)
    sd = x.std(axis=(0, 1), keepdims=True) + 1e-6
    return ((x - mu) / sd).reshape(len(x), -1)


def bar_vectors(td: TrackData, view: str) -> np.ndarray:
    """(n_bars, D) bar pattern vectors: mel view = onsets + energy, audio view = onsets."""

    def calc():
        parts = [_band_scaled(np.log1p(pos_strength(td, view)))]
        if view == "m":
            parts.append(_band_scaled(pos_energy(td)))
        return np.concatenate(parts, axis=1)

    return memo(td, f"bar_vectors_{view}", calc)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity."""
    na = np.linalg.norm(a, axis=1) + 1e-9
    nb = np.linalg.norm(b, axis=1) + 1e-9
    return (a * b).sum(axis=1) / (na * nb)


def lag_similarity(v: np.ndarray, lag: int) -> float:
    """Mean cosine similarity between bars i and i + lag (NaN if too short)."""
    if len(v) <= lag + 1:
        return float("nan")
    return float(cosine_rows(v[:-lag], v[lag:]).mean())


# ── Binary patterns ──────────────────────────────────────────────────────────


def active(td: TrackData, view: str) -> np.ndarray:
    """(n_bars, P, 5) bool: position has an onset. Threshold per band halfway
    between the median and the 95th percentile of its position strengths."""

    def calc():
        s = pos_strength(td, view)
        thr = 0.5 * (np.median(s, axis=(0, 1)) + np.percentile(s, 95, axis=(0, 1)))
        return s > thr[None, None, :]

    return memo(td, f"active_{view}", calc)


def metrical_weights(bpb: int, tpb: int) -> np.ndarray:
    """(P,) weights 0 (downbeat), -1 (half bar), -2 (beat), -3 (8th), -4 (16th)."""
    P = bpb * tpb
    w = np.empty(P)
    for p in range(P):
        if p == 0:
            w[p] = 0
        elif bpb % 2 == 0 and p == P // 2:
            w[p] = -1
        elif p % tpb == 0:
            w[p] = -2
        elif tpb >= 2 and p % (tpb // 2) == 0:
            w[p] = -3
        else:
            w[p] = -4
    return w


def syncopation(pattern: np.ndarray, w: np.ndarray) -> float:
    """LHL-style syncopation of one binary bar pattern, per onset (NaN if empty).
    An onset at p followed by silence on a stronger position q before the next
    onset scores w_q - w_p."""
    on = np.where(pattern)[0]
    if len(on) == 0:
        return float("nan")
    s = 0.0
    nxt = list(on[1:]) + [len(pattern)]
    for p, n in zip(on, nxt):
        if n > p + 1:
            wm = w[p + 1 : n].max()
            if wm > w[p]:
                s += wm - w[p]
    return s / len(on)


# ── High-res onsets ──────────────────────────────────────────────────────────


def onsets(td: TrackData) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per band: (onset times, peak heights) from the high-res flux. Local
    threshold = 30 % of the running maximum over 4 s (so quiet passages keep
    their onsets), never below 10 % of the band's global 99.5th percentile;
    prominence >= 15 % of the local maximum; peaks >= 40 ms apart."""

    def calc():
        out = []
        dist = max(1, int(0.04 * fe.HR_FPS))
        size = int(4.0 * fe.HR_FPS) | 1
        for b in range(td.hr.shape[1]):
            x = td.hr[:, b].astype(np.float64)
            local = np.maximum(scipy.ndimage.maximum_filter1d(x, size=size), 0.1 * np.percentile(x, 99.5) + 1e-9)
            pk, props = scipy.signal.find_peaks(x, distance=dist, prominence=0.0)
            keep = (x[pk] >= 0.3 * local[pk]) & (props["prominences"] >= 0.15 * local[pk])
            pk = pk[keep]
            out.append((pk / fe.HR_FPS, x[pk] / local[pk]))
        return out

    return memo(td, "onsets", calc)


def locate(td: TrackData, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Onset times -> (bar index, position, deviation in tatums) for onsets that
    fall inside a regular bar (others get bar index -1)."""
    g = td.grid
    bar = np.searchsorted(g.lo[:, 0], t, side="right") - 1
    ok = (bar >= 0) & (t < g.hi[np.clip(bar, 0, None), -1])
    bar = np.where(ok, bar, -1)
    pos = np.zeros(len(t), dtype=int)
    dev = np.zeros(len(t))
    for i in np.where(ok)[0]:
        b = bar[i]
        p = int(np.clip(np.searchsorted(g.hi[b], t[i], side="right"), 0, g.P - 1))
        pos[i] = p
        dev[i] = (t[i] - g.tatum[b, p]) / max(g.hi[b, p] - g.lo[b, p], 1e-6)
    return bar, pos, dev


def norm_hist(x: np.ndarray) -> np.ndarray:
    """Non-negative vector -> distribution (uniform if empty)."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    s = x.sum()
    return x / s if s > 0 else np.full(len(x), 1.0 / len(x))
