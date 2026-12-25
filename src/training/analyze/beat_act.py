"""
beat_this frame activations (beat / downbeat logits at 50 fps) for the grid.

beat_this (Foscarin, Schlüter, Widmer, ISMIR 2024; code MIT, checkpoints
CC BY 4.0) runs offline over the whole track. We keep the raw logits instead
of only the picked peaks so `grid.py` can do its own post-processing (sub-frame
peak refinement, gap filling, a meter HMM) and derive confidences from them.

The model is loaded once per process; inference holds the heavy-job lock.
"""
import os
import time

import numpy as np

from common import heavy_lock

#: Frames per second of the beat_this activations (hop 441 at 22050 Hz).
FPS = 50
#: Checkpoint short name (trained on everything except GTZAN, seed 0).
CHECKPOINT = "final0"

_MODEL = None
_MODEL_CKPT = None


def set_checkpoint(name: str) -> None:
    """Switch the checkpoint (e.g. "fold3" for held-out evaluation); the next call reloads."""
    global CHECKPOINT
    CHECKPOINT = name


def _device() -> str:
    """MPS when it works on this Mac, else CPU (env BEAT_THIS_DEVICE overrides)."""
    forced = os.environ.get("BEAT_THIS_DEVICE")
    if forced:
        return forced
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _model():
    """Lazily load beat_this' Audio2Frames (spectrogram + transformer)."""
    global _MODEL, _MODEL_CKPT
    if _MODEL is None or _MODEL_CKPT != CHECKPOINT:
        from beat_this.inference import Audio2Frames

        _MODEL = Audio2Frames(checkpoint_path=CHECKPOINT, device=_device())
        _MODEL_CKPT = CHECKPOINT
    return _MODEL


def activations(signal: np.ndarray, sr: int, what: str = "beat_this") -> tuple[np.ndarray, np.ndarray, float]:
    """Beat and downbeat logits (float32, 50 fps) of a mono or stereo signal.

    Returns:
        (beat_logits, downbeat_logits, seconds_of_compute)
    """
    with heavy_lock(what):
        started = time.time()
        beat, down = _model()(signal.astype(np.float64), sr)
        # .cpu() synchronises MPS, so the timing includes the actual compute.
        beat, down = beat.cpu().numpy().astype(np.float32), down.cpu().numpy().astype(np.float32)
        took = time.time() - started
    return beat, down, took


def spect_activations(spect: np.ndarray, what: str = "beat_this spect") -> tuple[np.ndarray, np.ndarray]:
    """Logits from a precomputed beat_this-style log-mel (frames × 128 at 50 fps).

    Used by the Harmonix evaluation, which only has spectrograms.
    """
    import torch

    model = _model()
    with heavy_lock(what):
        beat, down = model.spect2frames(torch.tensor(spect, dtype=torch.float32, device=model.device))
    return beat.cpu().numpy().astype(np.float32), down.cpu().numpy().astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logit → probability."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def pick_peaks(logits: np.ndarray, threshold: float = 0.0, radius: int = 3) -> np.ndarray:
    """Local maxima over ±`radius` frames above `threshold`, refined to sub-frame times.

    Mirrors beat_this' "minimal" post-processing (max-pool 7, logit > 0,
    adjacent-peak dedup) and adds parabolic interpolation, so times are not
    quantised to 20 ms. Returns times in seconds.
    """
    n = len(logits)
    if n < 3:
        return np.zeros(0)
    padded = np.pad(logits, radius, constant_values=-1e9)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    is_peak = (logits >= windows.max(axis=1)) & (logits > threshold)
    frames = np.flatnonzero(is_peak)
    # Plateaus give adjacent equal maxima: keep the first of each run.
    if len(frames) > 1:
        frames = frames[np.concatenate([[True], np.diff(frames) > 1])]
    times = []
    for f in frames:
        offset = 0.0
        if 0 < f < n - 1:
            a, b, c = logits[f - 1], logits[f], logits[f + 1]
            denom = a - 2 * b + c
            if denom < 0:
                offset = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
        times.append((f + offset) / FPS)
    return np.asarray(times)


def value_at(logits: np.ndarray, times: np.ndarray, radius: int = 2) -> np.ndarray:
    """Maximum logit within ±`radius` frames of each time (robust to small offsets)."""
    out = np.empty(len(times))
    for i, t in enumerate(times):
        f = int(round(t * FPS))
        lo, hi = max(0, f - radius), min(len(logits), f + radius + 1)
        out[i] = logits[lo:hi].max() if hi > lo else -30.0
    return out
