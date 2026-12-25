"""Input level handling: the live model's causal automatic gain
(`features.StreamingAGC`, read-only reference) for whole batches.

The live model never sees raw levels: its input is log1p mel AFTER the
streaming AGC, which tracks the loudness (3 s attack, 20 s release) and scales
every frame towards a fixed target. Runs trained with `--agc` do the same in
training, evaluation and inference, so a quiet phone recording and a mastered
track arrive at the network at the same level without any per-file gain.
`agc_gains` reproduces `StreamingAGC` exactly (tested), vectorised over a batch.
"""

from __future__ import annotations

import numba
import numpy as np
import torch

from gen.pattern.common import FPS  # also puts train/ on sys.path

import features as FT  # noqa: E402  (train/features.py, read-only)


def agc_gains(levels_db: np.ndarray) -> np.ndarray:
    """(B, T) frame levels in dB -> (B, T) gains in dB, each row from a fresh tracker."""
    return _gains(np.asarray(levels_db, np.float64), FPS, FT.AGC_SILENT_DB, FT.AGC_ATTACK_S, FT.AGC_RELEASE_S,
                  FT.AGC_TARGET_DB, FT.AGC_MIN_DB, FT.AGC_MAX_DB)


@numba.njit(cache=True)
def _gains(lv, fps, silent, attack, release, target, lo, hi):  # noqa: ANN001, ANN202
    """The sequential tracker, compiled (it was a tenth of every training step in numpy)."""
    out = np.zeros(lv.shape)
    for b in range(lv.shape[0]):
        est, n = np.nan, 0
        for i in range(lv.shape[1]):
            v = lv[b, i]
            if v >= silent:
                n += 1
                if np.isnan(est):
                    est = v
                else:
                    tau = min(attack if v > est else release, max(0.5, n / fps))
                    est += (1.0 - np.exp(-1.0 / (tau * fps))) * (v - est)
            if not np.isnan(est):
                out[b, i] = min(max(target - est, lo), hi)
    return out


def agc_logmel(mel: np.ndarray) -> np.ndarray:
    """(T, 80) log1p mel power of a full track -> the same after the AGC (float32)."""
    power = np.expm1(mel.astype(np.float64)).clip(min=0.0)
    g = agc_gains(FT.frame_levels(power)[None])[0]
    return np.log1p(power * 10 ** (g[:, None] / 10)).astype(np.float32)


def agc_batch(mel: torch.Tensor) -> torch.Tensor:
    """(B, T, 80) log1p mel on any device -> after the AGC, every chunk from a
    fresh tracker (as a stream that starts at the chunk). Only the (B, T)
    levels travel to the CPU for the sequential tracker."""
    power = torch.expm1(mel.float()).clamp_min(0.0)
    lv = 10 * torch.log10(power[:, :, FT.LEVEL_BANDS].mean(dim=2) + 1e-10)
    g = torch.from_numpy(agc_gains(lv.detach().cpu().numpy().astype(np.float64))).to(mel.device, torch.float32)
    return torch.log1p(power * torch.pow(10.0, g.unsqueeze(2) / 10))

