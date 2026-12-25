"""Approximate integrated loudness (ITU-R BS.1770 / EBU R128 style).

K-weighting = high shelf (+4 dB above ~1.7 kHz) + RLB high-pass (~38 Hz),
designed with RBJ biquads at the actual sample rate (close to the standard
48 kHz coefficients). Gating: 400 ms blocks, 75 % overlap, absolute gate
-70 LUFS, relative gate -10 LU.
"""

from __future__ import annotations

import numpy as np

from gen.render import dsp


def k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """Apply the K-weighting pre-filter (mono or stereo, axis 0)."""
    return dsp.sos_apply(x, np.array([dsp.biquad_section("highshelf", 1681.97, sr, 0.7072, 3.9998),
                                      dsp.biquad_section("hp", 38.135, sr, 0.5003)]))


def block_power(x: np.ndarray, sr: int, block_s: float = 0.4, hop_s: float = 0.1) -> np.ndarray:
    """Mean-square power (summed over channels) of overlapping blocks of the
    K-weighted signal."""
    y = k_weight(x, sr)
    p = (y ** 2) if y.ndim == 1 else (y[:, 0] ** 2 + y[:, 1] ** 2)
    b, h = int(block_s * sr), int(hop_s * sr)
    if p.shape[0] < b:
        return np.array([p.mean()]) if p.size else np.array([0.0])
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, p.shape[0] - b + 1, h)
    return (c[starts + b] - c[starts]) / b


def integrated_lufs(x: np.ndarray, sr: int) -> float:
    """Gated integrated loudness in LUFS (-inf-ish -120 for silence)."""
    z = block_power(x, sr)
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-20))
    g = z[lk > -70.0]
    if g.size == 0:
        return -120.0
    rel = -0.691 + 10 * np.log10(g.mean()) - 10.0
    g2 = z[(lk > -70.0) & (lk > rel)]
    if g2.size == 0:
        return -120.0
    return float(-0.691 + 10 * np.log10(g2.mean()))
