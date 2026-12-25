"""Signal front ends shared by every source (same code on both sides).

(a) Common mel: the Harmonix front end of src/training/train/features.py
    (22050 Hz, n_fft 2048, hop 1024, 80 slaney mel bands, log1p power), frame i
    at time i / MEL_FPS. Harmonix .npy files hold the raw power (80, T), so
    `harmonix_mel` only transposes and applies log1p.
(b) High-resolution onset bands (audio only): log-magnitude STFT at 22050 Hz,
    n_fft 1024, hop 128 (~172 fps), summed into 5 bands, half-wave-rectified
    first difference (spectral flux) per band.
(c) Chroma (audio only): librosa chroma_stft, hop 512, for chord-change rates.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "train")))
import features as train_features  # noqa: E402  (read-only reuse of the Harmonix front end)

# ── Constants ────────────────────────────────────────────────────────────────

SR = train_features.SR  # 22050
MEL_FPS = train_features.FPS  # ~21.533
HR_NFFT = 1024
HR_HOP = 128
HR_FPS = SR / HR_HOP  # ~172.27
CHROMA_HOP = 512
CHROMA_FPS = SR / CHROMA_HOP  # ~43.07

# Onset / energy bands (Hz): kick, bass + low mids, snare body / vocals,
# snare crack / claps, hats / cymbals.
BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 120.0),
    ("low", 120.0, 400.0),
    ("mid", 400.0, 2000.0),
    ("himid", 2000.0, 6000.0),
    ("high", 6000.0, 11025.0),
)
BAND_NAMES = tuple(b[0] for b in BANDS)
# Finer groups for the "layers" statistic (octave-ish, log spaced).
LAYER_EDGES = (20.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 11025.0)


def _mel_centers() -> np.ndarray:
    """Centre frequencies (Hz) of the 80 mel bands of the common front end."""
    import librosa

    return librosa.mel_frequencies(n_mels=train_features.N_MELS + 2, fmin=0.0, fmax=SR / 2, htk=False)[1:-1]


MEL_CENTERS = _mel_centers()


def mel_groups(edges: list[tuple[float, float]]) -> list[np.ndarray]:
    """Mel band indices per frequency range (each group has >= 1 band)."""
    out = []
    for lo, hi in edges:
        idx = np.where((MEL_CENTERS >= lo) & (MEL_CENTERS < hi))[0]
        if len(idx) == 0:  # very narrow range: nearest band
            idx = np.array([int(np.argmin(np.abs(MEL_CENTERS - (lo + hi) / 2)))])
        out.append(idx)
    return out


MEL_BAND_GROUPS = mel_groups([(lo, hi) for _, lo, hi in BANDS])
MEL_LAYER_GROUPS = mel_groups(list(zip(LAYER_EDGES[:-1], LAYER_EDGES[1:])))

# ── Audio ────────────────────────────────────────────────────────────────────


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Mono float64 samples and sample rate (soundfile reads wav/flac/mp3)."""
    return train_features.load_mono(path)


def resample_22k(x: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 22050 Hz (soxr, high quality) as float32."""
    if sr == SR:
        return x.astype(np.float32)
    import soxr

    return soxr.resample(x.astype(np.float32), sr, SR)


# ── (a) common mel ───────────────────────────────────────────────────────────


def audio_mel(x: np.ndarray, sr: int) -> np.ndarray:
    """(T, 80) float32 log1p mel power, exactly the Harmonix front end.
    The resampling uses scipy's resample_poly with the very FIR of
    train/features.StreamingResampler (bit-identical output, measured max
    |diff| = 0.0 on a 225 s track, ~2x faster than the streaming resampler)."""
    import scipy.signal

    if sr != SR:
        r = train_features.StreamingResampler(sr, SR)
        if not r.identity:
            x = scipy.signal.resample_poly(x, r.up, r.down, window=r.h)
        sr = SR
    return train_features.audio_to_logmel(x, sr)


def harmonix_mel(path: str) -> np.ndarray:
    """Harmonix (80, T) mel power .npy -> (T, 80) float32 log1p."""
    return np.log1p(np.load(path).T.astype(np.float32))


def mel_band_db(mel: np.ndarray, groups: list[np.ndarray] = MEL_BAND_GROUPS) -> np.ndarray:
    """(T, 80) log1p mel -> (T, G) band power in dB (sum of power per group)."""
    p = np.expm1(mel.astype(np.float64))
    return (10.0 * np.log10(np.stack([p[:, g].sum(axis=1) for g in groups], axis=1) + 1e-10)).astype(np.float32)


def mel_flux(mel: np.ndarray) -> np.ndarray:
    """(T, 80) log1p mel -> (T, 5) band spectral flux at the mel frame rate.
    Flux = half-wave-rectified frame difference of log mel, averaged per band."""
    d = np.diff(mel.astype(np.float32), axis=0, prepend=mel[:1].astype(np.float32))
    d = np.maximum(d, 0.0)
    return np.stack([d[:, g].mean(axis=1) for g in MEL_BAND_GROUPS], axis=1).astype(np.float32)


# ── (b) high-resolution onset bands ──────────────────────────────────────────


def hr_onset_bands(y22: np.ndarray) -> np.ndarray:
    """22050 Hz mono -> (T, 5) float32 band spectral flux at HR_FPS.
    Frame i is centred at i * HR_HOP / SR. Log compression log1p(100 |X|) makes
    the flux level-independent; per-band normalisation happens in the features."""
    import scipy.signal

    freqs = np.fft.rfftfreq(HR_NFFT, 1.0 / SR)
    win = scipy.signal.get_window("hann", HR_NFFT).astype(np.float32)
    pad = np.pad(y22.astype(np.float32), (HR_NFFT // 2, HR_NFFT // 2))
    n = 1 + (len(pad) - HR_NFFT) // HR_HOP
    band_idx = [np.where((freqs >= lo) & (freqs < hi))[0] for _, lo, hi in BANDS]
    out = np.zeros((n, len(BANDS)), dtype=np.float32)
    prev = None
    chunk = 4096  # frames per block (memory bound ~ 4096 x 513 floats)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = np.arange(s, e)[:, None] * HR_HOP + np.arange(HR_NFFT)[None, :]
        mag = np.abs(np.fft.rfft(pad[idx] * win, axis=1)).astype(np.float32)
        logm = np.log1p(100.0 * mag)
        first = logm[:1] if prev is None else prev
        d = np.maximum(np.diff(logm, axis=0, prepend=first), 0.0)
        prev = logm[-1:]
        for b, ix in enumerate(band_idx):
            out[s:e, b] = d[:, ix].mean(axis=1)
    return out


# ── (c) chroma ───────────────────────────────────────────────────────────────


def chroma(y22: np.ndarray) -> np.ndarray:
    """22050 Hz mono -> (T, 12) float32 chroma at CHROMA_FPS."""
    import librosa

    c = librosa.feature.chroma_stft(y=y22.astype(np.float32), sr=SR, n_fft=4096, hop_length=CHROMA_HOP)
    return c.T.astype(np.float32)
