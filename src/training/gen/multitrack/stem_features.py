"""Per-stem measurements of one song: loudness, band levels, onsets and pitch classes over time.

Input: a list of stems (each one or several audio files that are summed) and optionally the released mix.
Output `stems/<song>.npz` (n stems, T frames at `FPS_S` = 50 per second):
    ids      (n,)        stem names            groups (n,)  instrument group (drums, bass, vocals, other, fx)
    rms      (n, T)      mean power of the frame in dB (all channels)
    peak     (n, T)      peak in dB
    band     (n, T, 9)   power per frequency band in dB (edges: BANDS)
    flux     (n, T, 3)   onset strength in three bands (low / mid / high)
    chroma   (n, C, 12)  pitch-class energy at `FPS_C` = 10 per second
Nothing here decides anything; label.py does.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

SR = 44100
FPS_S = 50
FPS_C = 10
HOP = SR // FPS_S
N_FFT = 2048
BANDS = (0, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 22050)
FLUX_BANDS = ((0, 200), (200, 2500), (2500, 16000))
FLOOR_DB = -100.0


def load(path: str, sr: int = SR) -> np.ndarray:
    """Audio file -> (samples, channels <= 2) float32 at `sr`."""
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, :2]
    if r != sr:
        g = np.gcd(r, sr)
        x = resample_poly(x, sr // g, r // g, axis=0).astype(np.float32)
    return x


def db(p: np.ndarray) -> np.ndarray:
    """Power -> dB with a floor."""
    return 10 * np.log10(np.maximum(p, 10 ** (FLOOR_DB / 10)))


def measure(x: np.ndarray, n_frames: int) -> dict[str, np.ndarray]:
    """All measurements of one stem. `x` (samples, channels); frame i covers samples i*HOP .. (i+1)*HOP."""
    need = n_frames * HOP
    x = x[:need] if len(x) >= need else np.pad(x, ((0, need - len(x)), (0, 0)))
    fr = x.reshape(n_frames, HOP, x.shape[1])
    rms = db((fr**2).mean((1, 2)))
    peak = db(np.abs(fr).max((1, 2)) ** 2)
    # Band powers of the channel mean of |X|^2 (stereo width does not cancel).
    band = np.zeros((n_frames, len(BANDS) - 1), np.float32)
    flux = np.zeros((n_frames, len(FLUX_BANDS)), np.float32)
    spec = 0.0
    for c in range(x.shape[1]):
        f, _, z = stft(x[:, c], SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True)
        spec = spec + np.abs(z[:, :n_frames]) ** 2 / x.shape[1]
    for b in range(len(BANDS) - 1):
        k = (f >= BANDS[b]) & (f < BANDS[b + 1])
        band[:, b] = spec[k].sum(0)
    # Onsets: rise of the log spectrum against the level 40 ms before.
    top = spec.max() + 1e-12
    logs = np.log1p(spec / top * 1e4)
    rise = np.maximum(logs[:, 2:] - logs[:, :-2], 0)
    for i, (lo, hi) in enumerate(FLUX_BANDS):
        flux[2:, i] = rise[(f >= lo) & (f < hi)].sum(0)[: n_frames - 2]
    return {"rms": rms.astype(np.float16), "peak": peak.astype(np.float16), "band": db(band).astype(np.float16),
            "flux": flux.astype(np.float16), "chroma": chroma(x.mean(1)).astype(np.float16)}


def chroma(mono: np.ndarray) -> np.ndarray:
    """(C, 12) pitch-class energy, 55 .. 2000 Hz, 2.7 Hz resolution so that bass notes separate."""
    y = resample_poly(mono, 1, 4)
    f, _, z = stft(y, SR / 4, nperseg=4096, noverlap=4096 - SR // 4 // FPS_C, boundary="even", padded=True)
    k = np.nonzero((f >= 50) & (f <= 2000))[0]
    pc = np.round(12 * np.log2(f[k] / 440)).astype(int) % 12
    p = np.abs(z[k]) ** 2 / np.maximum(f[k][:, None] / 200, 1)
    out = np.zeros((p.shape[1], 12), np.float32)
    for c in range(12):
        out[:, c] = p[pc == c].sum(0)
    return np.sqrt(out)


def extract(stems: list[dict], out: Path) -> dict:
    """Measures all stems of a song ({"id", "group", "paths"}) and writes the npz. Returns basic facts."""
    lens = [sf.info(p).frames / sf.info(p).samplerate for s in stems for p in s["paths"]]
    n_frames = int(np.ceil(max(lens) * FPS_S))
    rows = []
    for s in stems:
        x = load(s["paths"][0])
        for p in s["paths"][1:]:  # left / right or double-tracked parts of one instrument
            y = load(p)
            n, c = max(len(x), len(y)), max(x.shape[1], y.shape[1])
            x = np.pad(np.broadcast_to(x, (len(x), c)) if x.shape[1] < c else x, ((0, n - len(x)), (0, 0)))
            y = np.pad(np.broadcast_to(y, (len(y), c)) if y.shape[1] < c else y, ((0, n - len(y)), (0, 0)))
            x = x + y
        rows.append(measure(x, n_frames))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    tmp = out.with_name(out.stem + ".tmp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, ids=np.array([s["id"] for s in stems]), groups=np.array([s["group"] for s in stems]), **arrays)
    os.replace(tmp, out)
    return {"seconds": n_frames / FPS_S}
