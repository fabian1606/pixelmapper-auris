"""The batch AGC must equal the live model's StreamingAGC."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import torch

from gen.pattern.agc import agc_batch, agc_logmel

import features as FT  # noqa: E402  (path set by gen.pattern.common)


def fake_power(seed: int, t: int = 700) -> np.ndarray:
    """Mel power with a silent start, a loud part, a quiet part and a level jump."""
    rng = np.random.default_rng(seed)
    p = rng.gamma(2.0, 1.0, (t, 80))
    p[:20] = 0.0
    p[200:400] *= 0.001
    p[400:] *= 30.0
    return p * 10 ** rng.uniform(-3, 1)


def test_equals_streaming_agc() -> None:
    """Same output as features.StreamingAGC, for single tracks and inside a batch."""
    powers = [fake_power(s) for s in range(3)]
    ref = [FT.StreamingAGC().push(p) for p in powers]
    for p, r in zip(powers, ref):
        assert np.allclose(agc_logmel(np.log1p(p)), r, rtol=1e-4, atol=1e-4)
    batch = torch.from_numpy(np.log1p(np.stack(powers))).float()
    assert np.allclose(agc_batch(batch).numpy(), np.stack(ref), rtol=1e-3, atol=1e-3)


def test_gain_invariance() -> None:
    """A recording 30 dB quieter arrives at the network (almost) identical — no hand gain needed."""
    p = np.random.default_rng(7).gamma(2.0, 1.0, (700, 80)) * 5.0  # level ~10 dB: both versions inside the gain clamp
    a, b = agc_logmel(np.log1p(p)), agc_logmel(np.log1p(p * 1e-3))
    assert np.abs(a - b).max() < 0.02
