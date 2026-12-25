"""Tonal balance of the master: measure the long-term spectral shape of a
mix and correct it gently towards the shape of real, mastered music.

What a mastering engineer does with a reference track: compare the tonal
balance, then apply a broad, small EQ. Here:

1. `mel_shape(x, sr)`: the gain-independent spectral shape (80 mel bands,
   band dB minus the frame's mean dB, median over frames) — the same measure
   as src/training/train/features.py `_profile` (22.05 kHz, n_fft 2048,
   Slaney mel 0..11025 Hz), implemented here without that dependency.
2. `match_curve(shape, strength, max_db, offset)`: the deviation from
   `TARGET_SHAPE` (+ a per-track random `offset`, so tracks keep a natural
   spread instead of all landing on the same curve) at N control bands; the
   correction is `-strength * deviation`, limited to +-`max_db`.
3. `apply_curve(x, sr, curve)`: a linear-phase FIR EQ (symmetric, applied
   centred, so onsets keep their exact sample position).

`TARGET_SHAPE` is the mean per-track shape of 300 Harmonix Set mel
spectrograms (data/train/harmonix/melspecs, measured
2026-12-19 with render/diag.py); only these 80 numbers of the real data are
used. Its per-track standard deviation there is ~2-3 dB per 10-band group,
which is what `random_offset` reproduces.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

MEL_SR = 22050
N_FFT = 2048
N_MELS = 80

# Mean per-track spectral shape of real music (dB re frame mean), 80 mel bands.
TARGET_SHAPE = np.array([
    17.4, 20.4, 17.2, 15.1, 13.5, 12.0, 10.7, 9.7, 9.0, 8.4, 7.7, 7.1, 6.3, 6.0, 5.4, 5.4, 4.8, 4.5, 4.2, 3.5,
    3.5, 3.4, 2.3, 2.3, 2.6, 2.2, 1.7, 2.0, 1.9, 1.5, 1.5, 1.0, 1.1, 1.1, 1.2, 0.9, 1.1, 1.0, 0.3, 0.3,
    0.5, 0.4, 0.4, 0.5, 0.3, -0.2, -0.4, -0.7, -1.3, -1.6, -1.7, -1.8, -2.1, -2.3, -2.8, -3.2, -3.6, -4.2, -4.8, -5.3,
    -5.7, -6.2, -6.7, -7.1, -7.4, -7.8, -8.2, -8.6, -8.9, -9.3, -9.7, -10.2, -10.6, -11.0, -11.4, -11.9, -12.3, -12.8,
    -14.6, -21.7])

# Control bands (first, last mel band inclusive) of the correction curve:
# sub, bass, low mids, then ~10-band groups; the top two bands are left out
# (resampler roll-off of the reference).
CONTROL_BANDS = ((0, 1), (2, 4), (5, 9), (10, 19), (20, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 77))
FIR_TAPS = 2047  # linear-phase EQ length at 44.1 kHz (~21 Hz resolution)


def _hz_to_mel(f):
    """Slaney mel scale (linear below 1 kHz, log above), as librosa."""
    f = np.asarray(f, dtype=np.float64)
    lin = f / (200.0 / 3)
    log = 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log, lin)


def _mel_to_hz(m):
    """Inverse of `_hz_to_mel`."""
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3))


@lru_cache(maxsize=1)
def mel_filterbank() -> np.ndarray:
    """(80, 1025) Slaney-normalised mel filterbank, 0..11025 Hz (= librosa.filters.mel defaults)."""
    fft_f = np.linspace(0.0, MEL_SR / 2, N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(MEL_SR / 2), N_MELS + 2))
    fb = np.zeros((N_MELS, fft_f.size))
    for i in range(N_MELS):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((fft_f - lo) / (mid - lo), (hi - fft_f) / (hi - mid)))
        fb[i] *= 2.0 / (hi - lo)
    return fb


@lru_cache(maxsize=1)
def band_centres() -> np.ndarray:
    """Centre frequency (Hz) of each mel band."""
    return _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(MEL_SR / 2), N_MELS + 2))[1:-1]


def mel_power(x: np.ndarray, sr: int, hop: int = 4096) -> np.ndarray:
    """(T, 80) mel power of a mono/stereo signal (mono mix-down, resampled
    to 22.05 kHz); `hop` 4096 = every 4th frame of the reference front end."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if sr != MEL_SR:
        g = np.gcd(int(sr), MEL_SR)
        mono = signal.resample_poly(mono, MEL_SR // g, int(sr) // g)
    if mono.shape[0] < N_FFT:
        mono = np.pad(mono, (0, N_FFT - mono.shape[0]))
    idx = np.arange(0, mono.shape[0] - N_FFT + 1, hop)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = np.stack([mono[i:i + N_FFT] for i in idx]) * win
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return spec @ mel_filterbank().T


def shape_from_power(p: np.ndarray) -> np.ndarray | None:
    """Spectral shape (80,) of mel power frames; None when (almost) silent.
    Frames more than 50 dB below the loud frames are ignored."""
    tot = p.sum(axis=1)
    if tot.size == 0 or tot.max() <= 0:
        return None
    keep = tot > np.percentile(tot, 95) * 1e-5
    if keep.sum() < 4:
        return None
    db = 10.0 * np.log10(p[keep] + 1e-13 * float(np.percentile(tot, 95)))  # floor only guards log(0)
    return np.median(db - db.mean(axis=1, keepdims=True), axis=0)


def mel_shape(x: np.ndarray, sr: int) -> np.ndarray | None:
    """Spectral shape (80,) of a signal (see module docstring)."""
    return shape_from_power(mel_power(x, sr))


def control(v: np.ndarray) -> np.ndarray:
    """Mean of an 80-band vector per control band."""
    return np.array([v[a:b + 1].mean() for a, b in CONTROL_BANDS])


def control_freqs() -> np.ndarray:
    """Geometric-mean centre frequency (Hz) of each control band."""
    f = band_centres()
    return np.array([float(np.exp(np.log(f[a:b + 1]).mean())) for a, b in CONTROL_BANDS])


def random_offset(rng: np.random.Generator, tilt_db: float = 1.8, low_db: float = 1.5, point_db: float = 1.3) -> np.ndarray:
    """Per-track target offset at the control bands: a random spectral tilt
    (dB over the whole range, normal), a random low-end offset and small
    independent per-band offsets — the natural spread between real tracks."""
    n = len(CONTROL_BANDS)
    pos = np.linspace(-0.5, 0.5, n)
    off = rng.normal(0.0, tilt_db) * 2.0 * pos + rng.normal(0.0, point_db, n)
    off[:3] += rng.normal(0.0, low_db)
    off[0] += rng.normal(0.0, low_db)
    return off - off.mean()


def match_curve(shape: np.ndarray, strength: float, max_db: float, offset: np.ndarray | None = None) -> np.ndarray:
    """Correction (dB) at the control bands: -strength * (shape - target), clamped to +-max_db."""
    dev = control(shape) - control(TARGET_SHAPE)
    if offset is not None:
        dev = dev - np.asarray(offset)
    dev = dev - dev.mean()  # overall gain is not part of the balance
    return np.clip(-float(strength) * dev, -float(max_db), float(max_db))


def fir_from_curve(curve_db: np.ndarray, sr: int, taps: int = FIR_TAPS) -> np.ndarray:
    """Linear-phase FIR whose magnitude follows `curve_db` at the control
    frequencies (interpolated over log-frequency, flat beyond the ends)."""
    cf = control_freqs()
    grid = np.concatenate([[0.0], np.geomspace(20.0, min(20000.0, sr / 2 * 0.98), 96), [sr / 2]])
    g_db = np.interp(np.log(np.maximum(grid, 1.0)), np.log(cf), np.asarray(curve_db, dtype=np.float64))
    return signal.firwin2(taps, grid, 10.0 ** (g_db / 20.0), fs=sr)


def apply_curve(x: np.ndarray, sr: int, curve_db: np.ndarray) -> np.ndarray:
    """Apply the correction curve as a centred (zero-delay) linear-phase EQ."""
    if not np.any(np.abs(curve_db) > 0.05):
        return x
    h = fir_from_curve(curve_db, sr)
    if x.ndim == 1:
        return signal.oaconvolve(x, h, mode="same")
    return signal.oaconvolve(x, h[:, None], mode="same", axes=0)
