"""Tests of the causal streaming decoder and the one-to-one cue counting."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np

from gen.pattern.common import FPS
from gen.pattern.decode import cue_counts, event_frames, stream_events


def bumps(n: int = 600, seed: int = 0) -> np.ndarray:
    """Random smooth detector output with peaks of different heights."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for c in rng.integers(10, n - 10, 30):
        x += rng.uniform(0.3, 1.0) * np.exp(-0.5 * ((np.arange(n) - c) / rng.uniform(1.5, 5)) ** 2)
    return np.clip(x, 0, 1).astype(np.float32)


def test_emission_is_one_frame_after_the_peak_and_never_backdated() -> None:
    """A single peak at frame 50 is emitted at frame 51."""
    p = np.zeros(200, np.float32)
    p[48:53] = [0.2, 0.6, 0.9, 0.6, 0.2]
    emit, peak = stream_events(p, 0.5)
    assert emit.tolist() == [51] and peak.tolist() == [50]


def test_first_peak_wins_and_cooldown_holds() -> None:
    """A stronger peak inside the cooldown does not replace the first one (the offline picker prefers it)."""
    p = np.zeros(300, np.float32)
    p[50], p[60] = 0.6, 0.95  # 10 frames apart < 1 s
    p[120] = 0.7
    emit, _ = stream_events(p, 0.5)
    assert emit.tolist() == [51, 121]
    assert event_frames(p, 0.5).tolist() == [60, 120]  # offline: the stronger, later peak
    assert np.all(np.diff(emit) >= int(round(FPS)))


def test_one_hump_is_one_cue() -> None:
    """A broad hump with two maxima gives one cue; after a real fall the next one counts."""
    p = np.zeros(300, np.float32)
    p[50:110] = 0.8
    p[50], p[90] = 0.9, 0.95
    p[160] = 0.9
    assert len(stream_events(p, 0.5)[0]) > 2
    assert stream_events(p, 0.5, fall=0.6)[0].tolist() == [51, 161]


def test_prefix_invariance() -> None:
    """The cues of the first N frames never change when more audio arrives; the offline picker's do."""
    changed_offline = 0
    for seed in range(20):
        p = bumps(seed=seed)
        full, _ = stream_events(p, 0.4)
        off_full = event_frames(p, 0.4)
        for n in (150, 300, 450):
            part, _ = stream_events(p[:n], 0.4)
            assert part.tolist() == full[full < n].tolist()
            changed_offline += event_frames(p[:n], 0.4).tolist() != off_full[off_full < n].tolist()
    assert changed_offline > 0  # the strongest-first picker is not causal


def test_cue_counts_are_one_to_one() -> None:
    """Three detections around one reference are one hit and two redundant triggers."""
    c = cue_counts(np.array([10.0, 30.0]), np.array([9.8, 10.1, 10.3, 20.0]), 0.5)
    assert (c["hit"], c["redundant"], c["off"], c["n_est"]) == (1, 2, 1, 4)
    assert abs(c["delays"][0] - 0.1) < 1e-6  # the closest detection is the match
