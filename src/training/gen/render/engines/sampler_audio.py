"""Sample preparation + process-wide cache for the sampler engine.

`prepared(lib, sample_id, sr)` returns a cleaned float32 `(n, 2)` copy of a
library sample and its peak:
- the leading silence is trimmed exactly to the onset sample (first sample
  above -40 dB re peak), so the transient sits at sample 0 (the library
  already guarantees this; we re-check because packs differ);
- DC is removed (5 Hz one-pole high-pass, keeps kick lows);
- a 0.25 ms fade-in is applied only when the first sample is already loud
  (a step would click); the attack itself stays intact;
- the tail is cut below -70 dB re peak (capped at `max_s`) and faded out
  with a 10 ms cosine, so every one-shot ends at exactly 0.
Results are cached in a module-level LRU bounded to `CACHE_BYTES` (300 MB).
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from gen.render.dsp import onepole_hp

CACHE_BYTES = 300 * 1024 * 1024
ONSET_DB = -40.0
TAIL_DB = -70.0

_cache: OrderedDict = OrderedDict()
_cache_bytes = 0
_lock = threading.Lock()


def clean_sample(x: np.ndarray, sr: int, max_s: float = 6.0) -> tuple[np.ndarray, float]:
    """Trim / DC-block / fade a raw `(n, 2)` sample; returns (audio, peak)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    mag = np.max(np.abs(x), axis=1)
    peak = float(mag.max()) if mag.size else 0.0
    if peak <= 1e-9:
        return np.zeros((1, 2), dtype=np.float32), 0.0
    # Onset: first sample above -40 dB re peak -> sample 0.
    start = int(np.argmax(mag > peak * 10 ** (ONSET_DB / 20.0)))
    x = x[start:]
    x = onepole_hp(x, 5.0, sr)
    mag = np.max(np.abs(x), axis=1)
    peak = float(mag.max())
    # A loud first sample would click: tiny 0.25 ms ramp (attack kept intact).
    if mag[0] > 0.3 * peak:
        k = min(max(int(0.00025 * sr), 2), x.shape[0])
        x[:k] *= np.linspace(0.3, 1.0, k)[:, None]
    # Tail: cut below -70 dB re peak (and at max_s), cosine fade-out.
    above = np.nonzero(mag > peak * 10 ** (TAIL_DB / 20.0))[0]
    fo = int(0.01 * sr)
    end = min(int(above[-1]) + 1 + fo, x.shape[0], int(max_s * sr))
    x = x[:end]
    fo = min(fo, end)
    if fo > 1:
        x[end - fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo)))[:, None]
    return x.astype(np.float32), float(np.max(np.abs(x)))


def body_rise_ms(x: np.ndarray, sr: int) -> float:
    """Time (ms) until the 10 ms mean level of a one-shot reaches 70 % of its
    maximum within the first 150 ms. Kicks whose body swells late (measured:
    22 % of the library's electronic kicks need more than 20 ms, 13 % more
    than 30 ms) put the low-band onset audibly behind the note."""
    from scipy import ndimage

    mag = np.abs(x.mean(axis=1) if x.ndim == 2 else x)[: int(0.15 * sr)]
    if mag.size == 0 or mag.max() <= 0:
        return 0.0
    env = ndimage.uniform_filter1d(mag.astype(np.float64), max(int(0.01 * sr), 1), mode="constant")
    return float(np.argmax(env >= 0.7 * env.max()) / sr * 1000.0)


def prepared(lib, sample_id: str, sr: int, max_s: float = 6.0) -> tuple[np.ndarray, float]:
    """Cleaned sample `(audio float32 (n,2), peak)` from the process cache."""
    global _cache_bytes
    key = (getattr(lib, "root", None), sample_id, int(sr), float(max_s))
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    raw = lib.load(sample_id, sr)
    val = clean_sample(raw, sr, max_s)
    val[0].setflags(write=False)  # shared: callers copy before modifying
    with _lock:
        if key not in _cache:
            _cache[key] = val
            _cache_bytes += val[0].nbytes
        while _cache_bytes > CACHE_BYTES and len(_cache) > 1:
            _, old = _cache.popitem(last=False)
            _cache_bytes -= old[0].nbytes
    return val


def clear_cache() -> None:
    """Drop all cached samples (tests)."""
    global _cache_bytes
    with _lock:
        _cache.clear()
        _cache_bytes = 0
