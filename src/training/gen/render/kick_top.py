"""Kick "top" layer: a short broadband click under kicks that have none.

Why (measured 2026-12-19, diag_beats.py): many library kicks are pure sub
thumps (energy above 1 kHz 25-40 dB below the hit, some with a 10-20 ms soft
attack). In a mix with off-beat hats, stabs and a rolling bass the beat then
exists only below ~150 Hz; in the mid and high bands the OFF-beat is the
stronger event (on-beat / off-beat onset strength -2.4 dB in generated
techno, +3.5 dB in real FMA techno), and the beat tracker locks onto the
off-beat in 6-7 of 10 techno tracks. Producers layer a click / "top" over
such kicks; this module does the same, and only where it is missing.

`add_kick_top` measures the attack brightness of the dry kick layer
(`top_ratio_db`: peak of the 1 kHz high-passed signal in the first 20 ms of
a hit relative to the hit's peak, median over the strong hits). When it is
below the floor drawn for the layer (`TOP_FLOOR_DB` per genre), a click is
added at every note onset, scaled to that hit's own peak, so velocity
dynamics, ghosts and chokes stay as they are. The click starts exactly at
the note's sample (timing contract of the renderer).

Click: band-passed noise burst (1.2-2.5 kHz .. 6-9 kHz, decay 2.5-5 ms)
plus a damped "knock" sine (1.6-3.4 kHz, decay 3-6 ms), a few noise variants
used round robin.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

# Floor of the attack brightness per genre (dB re hit peak): the layer's
# target is drawn uniformly from the range; kicks already above it are left alone.
TOP_FLOOR_DB = {
    "house": (-10.0, -5.0), "techno": (-10.0, -5.0), "dnb": (-13.0, -8.0),
    "hiphop": (-17.0, -11.0), "pop": (-14.0, -9.0), "band": (-16.0, -11.0),
}
DEFAULT_FLOOR_DB = (-15.0, -10.0)
TOLERANCE_DB = 1.5  # kicks within this of their target stay untouched
HP_HZ = 1000.0  # "top" = content above this
ATTACK_S = 0.02  # window of the attack measurement
HIT_S = 0.06  # window of the hit peak
N_VARIANTS = 4
CLICK_S = 0.04
ENABLED = True  # diag_beats.py switches this off for its "no_top" variant


def hit_peaks(x: np.ndarray, onsets: np.ndarray, sr: int, win_s: float = HIT_S) -> np.ndarray:
    """Peak |x| (max over channels) in the window after each onset sample."""
    w = max(int(win_s * sr), 1)
    mag = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    return np.array([mag[i:i + w].max() if i < len(mag) else 0.0 for i in onsets])


def top_ratio_db(x: np.ndarray, onsets: np.ndarray, sr: int, max_hits: int = 64) -> float | None:
    """Attack brightness of a kick layer (dB), None without usable hits.

    Median over the strongest hits of: peak of the 1 kHz high-passed mono
    signal in the first 20 ms / peak of the hit in the first 60 ms.
    """
    if len(onsets) == 0:
        return None
    full = hit_peaks(x, onsets, sr)
    if full.max() <= 1e-9:
        return None
    strong = onsets[full >= 0.5 * np.median(full[full > 0])]
    if len(strong) > max_hits:
        strong = strong[np.linspace(0, len(strong) - 1, max_hits).astype(int)]
    sos = signal.butter(4, HP_HZ, "hp", fs=sr, output="sos")
    mono = x.mean(axis=1) if x.ndim == 2 else x
    w, a = int(HIT_S * sr), int(ATTACK_S * sr)
    ratios = []
    for i in strong:
        seg = mono[i:i + w]
        if len(seg) < a:
            continue
        hi = np.abs(signal.sosfilt(sos, seg)[:a]).max()
        ratios.append(hi / max(np.abs(seg).max(), 1e-12))
    if not ratios:
        return None
    return float(20.0 * np.log10(max(float(np.median(ratios)), 1e-6)))


def make_clicks(sr: int, rng: np.random.Generator) -> np.ndarray:
    """`(N_VARIANTS, n)` click one-shots with peak 1 (see module docstring)."""
    n = int(CLICK_S * sr)
    t = np.arange(n) / sr
    lo, hi = rng.uniform(1200.0, 2500.0), rng.uniform(6000.0, 9000.0)
    sos = signal.butter(2, [lo, hi], "bp", fs=sr, output="sos")
    tau_n, tau_s = rng.uniform(0.0025, 0.005), rng.uniform(0.003, 0.006)
    f_knock, knock = rng.uniform(1600.0, 3400.0), rng.uniform(0.3, 0.8)
    out = np.empty((N_VARIANTS, n))
    for k in range(N_VARIANTS):
        noise = signal.sosfilt(sos, rng.standard_normal(n)) * np.exp(-t / tau_n)
        noise /= max(np.abs(noise).max(), 1e-9)
        c = noise + knock * np.sin(2 * np.pi * f_knock * t) * np.exp(-t / tau_s)
        c[-64:] *= np.linspace(1.0, 0.0, 64)  # end at exactly 0
        out[k] = c / np.abs(c).max()
    return out


def add_kick_top(dry: np.ndarray, notes: list, sr: int, rng: np.random.Generator, style: str) -> tuple[np.ndarray, dict]:
    """Add the click layer to the dry kick layer `(n, 2)` when its attack is
    too dull; returns (audio, info for `layer_info`)."""
    lo, hi = TOP_FLOOR_DB.get(style, DEFAULT_FLOOR_DB)
    target = float(rng.uniform(lo, hi))
    clicks = make_clicks(sr, rng)  # drawn always: the RNG stream does not depend on the decision
    n = dry.shape[0]
    onsets = np.array([int(round(nt.t * sr)) for nt in notes], dtype=np.int64)
    onsets = onsets[(onsets >= 0) & (onsets < n)]
    measured = top_ratio_db(dry, onsets, sr) if ENABLED else None
    info = {"kick_top_measured_db": None if measured is None else round(measured, 1)}
    if measured is None or measured >= target - TOLERANCE_DB:
        return dry, info
    # Amplitude that lifts the attack to the target (the existing top adds incoherently).
    amp = float(np.sqrt(max(10 ** (target / 10.0) - 10 ** (measured / 10.0), 0.0)))
    peaks = hit_peaks(dry, onsets, sr)
    out = dry.copy()
    m = clicks.shape[1]
    for k, (i, pk) in enumerate(zip(onsets, peaks)):
        if pk <= 1e-7:
            continue
        seg = clicks[k % N_VARIANTS][: n - i] * (amp * pk)
        out[i:i + m] += seg[:, None]
    info["kick_top_db"] = round(target, 1)
    return out, info
