"""Ear-less sanity checks of a `RenderResult` (`check_render`).

They cannot say whether a track sounds good, only catch gross faults:
- clipping: sample peak below 0 dBFS; estimated true (4x oversampled) peak of
  the loudest 2 s; share of samples sitting at the limiter ceiling,
- loudness: integrated LUFS inside LUFS_RANGE, crest factor not crushed,
- DC offset of the mix, non-finite samples,
- silent layers: a layer that has notes but an (almost) silent stem,
- stems sum to the pre-master (error relative to the pre-master RMS).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

LUFS_RANGE = (-16.0, -5.0)  # sane integrated loudness of a mastered track
MIN_CREST_DB = 6.0  # peak / RMS below this = crushed
MAX_DC = 2e-3  # |mean| of a channel
MAX_STEM_ERR_DB = -60.0  # stems-sum error relative to the pre-master RMS
SILENT_PEAK = 1e-5  # stem peak below this = silent
MAX_TRUE_PEAK_DB = 1.0  # inter-sample overshoot tolerated above 0 dBFS


def _db(x: float) -> float:
    """Amplitude -> dB (floored)."""
    return float(20.0 * np.log10(max(float(x), 1e-12)))


def true_peak_db(mix: np.ndarray, sr: int, win_s: float = 2.0) -> float:
    """4x oversampled peak (dBFS) of the loudest `win_s` window of the mix."""
    n = mix.shape[0]
    w = min(int(win_s * sr), n)
    i = int(np.argmax(np.abs(mix).max(axis=1)))
    a = max(0, min(i - w // 2, n - w))
    up = resample_poly(mix[a:a + w].astype(np.float64), 4, 1, axis=0)
    return _db(np.abs(up).max())


def check_render(res, notes_per_layer: dict | None = None) -> dict:
    """Checks on a RenderResult that still holds its stems; returns a
    JSON-serialisable dict with the measurements, `problems` and `ok`."""
    mix = np.asarray(res.mix, dtype=np.float64)
    pre = np.asarray(res.premaster, dtype=np.float64)
    problems: list[str] = []
    finite = bool(np.all(np.isfinite(mix)) and np.all(np.isfinite(pre)))
    if not finite:
        problems.append("non-finite samples")
        mix = np.nan_to_num(mix)
    peak = float(np.abs(mix).max()) if mix.size else 0.0
    rms = float(np.sqrt(np.mean(mix ** 2))) if mix.size else 0.0
    lufs = float(res.master_info.get("lufs", -120.0))
    dc = float(np.abs(mix.mean(axis=0)).max()) if mix.size else 0.0
    tp = true_peak_db(mix, res.sr) if mix.size else -120.0
    at_ceiling = float((np.abs(mix).max(axis=1) >= peak * 0.999).mean()) if peak > 0 else 0.0
    if peak >= 1.0:
        problems.append(f"sample peak {_db(peak):.2f} dBFS")
    if tp > MAX_TRUE_PEAK_DB:
        problems.append(f"true peak {tp:.2f} dBTP")
    if not LUFS_RANGE[0] <= lufs <= LUFS_RANGE[1]:
        problems.append(f"loudness {lufs:.1f} LUFS")
    crest = _db(peak) - _db(rms)
    if crest < MIN_CREST_DB:
        problems.append(f"crest factor {crest:.1f} dB")
    if dc > MAX_DC:
        problems.append(f"DC {dc:.4f}")
    silent, err_db = [], -200.0
    if res.stems:
        total = np.zeros_like(pre)
        for lid, stem in res.stems.items():
            total += stem
            has_notes = True if notes_per_layer is None else notes_per_layer.get(lid, 0) > 0
            if has_notes and float(np.abs(stem).max()) < SILENT_PEAK:
                silent.append(lid)
        pre_rms = float(np.sqrt(np.mean(pre ** 2)))
        err_db = _db(float(np.sqrt(np.mean((total - pre) ** 2))) / max(pre_rms, 1e-12))
        if err_db > MAX_STEM_ERR_DB:
            problems.append(f"stems do not sum to the pre-master ({err_db:.1f} dB)")
        if silent:
            problems.append(f"silent layers: {', '.join(silent)}")
    return {"ok": not problems, "problems": problems, "finite": finite, "peak_db": _db(peak),
            "true_peak_db": tp, "at_ceiling_frac": at_ceiling, "lufs": lufs, "crest_db": crest, "dc": dc,
            "stem_sum_err_db": err_db, "silent_layers": silent}
