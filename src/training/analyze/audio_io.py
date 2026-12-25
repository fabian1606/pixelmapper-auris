"""
Audio loading and small JSON helpers shared by the grid / separation / harmony /
structure modules of the offline analyzer.

Kept separate so every module reads audio the same way (float32, channels last,
optional mono downmix and resampling with soxr, which beat_this also uses).
"""
import json
import os

import numpy as np
import soundfile as sf


def load_audio(path: str, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Read an audio file as float32.

    Args:
        path: any file libsndfile reads (wav, flac, ogg, mp3 with libsndfile ≥ 1.1).
        sr: target sample rate; None keeps the file's rate.
        mono: True downmixes to shape (n,), False returns shape (n, channels).
    Returns:
        (signal, sample_rate)
    """
    x, file_sr = sf.read(path, dtype="float32", always_2d=True)
    if mono:
        x = x.mean(axis=1)
    if sr is not None and sr != file_sr:
        import soxr

        x = soxr.resample(x, file_sr, sr).astype(np.float32)
        file_sr = sr
    return x, file_sr


def duration_of(path: str) -> float:
    """Length of an audio file in seconds without reading the samples."""
    info = sf.info(path)
    return info.frames / info.samplerate


def to_mono(x: np.ndarray) -> np.ndarray:
    """Channels-last signal → mono (no-op for 1-D input)."""
    return x if x.ndim == 1 else x.mean(axis=1)


# ── JSON helpers ─────────────────────────────────────────────────────────────


def read_json(path: str) -> dict | None:
    """Read a JSON file, or None when it is missing or unreadable (e.g. a run died while writing)."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_json(path: str, data: dict) -> None:
    """Write JSON atomically (temp file + rename) so a killed process never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def merge_json(path: str, key: str, value) -> None:
    """Set one top-level key of a JSON file, keeping the others (used for timing.json)."""
    data = read_json(path) or {}
    data[key] = value
    write_json(path, data)


def rounded(values, digits: int = 3) -> list:
    """Round a sequence of numbers for compact JSON."""
    return [round(float(v), digits) for v in values]
