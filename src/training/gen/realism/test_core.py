"""Unit tests of the grid, the label adapter, the distances and the transforms
(synthetic inputs only, fast). Run: $PY -m pytest src/training/gen/realism -q"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np  # noqa: E402

from gen.realism import frontend as fe  # noqa: E402
from gen.realism.distances import frechet, js_divergence  # noqa: E402
from gen.realism.fakes import apply_transform  # noqa: E402
from gen.realism.feats.common import metrical_weights, syncopation  # noqa: E402
from gen.realism.genres import harmonix_keys  # noqa: E402
from gen.realism.sources import parse_labels  # noqa: E402
from gen.realism.trackdata import TrackData, build_grid, window_mean  # noqa: E402

# ── Grid ─────────────────────────────────────────────────────────────────────


def test_grid_four_four():
    """120 BPM 4/4: 16 positions per bar, tatums every 125 ms."""
    beats = np.arange(64) * 0.5
    g = build_grid(beats, beats[::4], smooth=False)
    assert g.bpb == 4 and g.P == 16
    assert np.allclose(np.diff(g.tatum[0]), 0.125)
    assert np.allclose(g.hi - g.lo, 0.125)
    assert g.n_bars == 15  # the last downbeat has no full bar after it


def test_grid_three_four():
    """3/4 -> 12 positions per bar."""
    beats = np.arange(48) * 0.5
    g = build_grid(beats, beats[::3], smooth=False)
    assert g.bpb == 3 and g.P == 12


def test_window_mean_exact():
    """Mean over windows equals the analytic mean of a step signal."""
    fps = 10.0
    x = np.zeros((100, 1))
    x[50:] = 1.0  # frames >= 50 are 1 -> signal is 1 from t = 4.95 s
    m = window_mean(x, fps, np.array([0.0, 4.95, 3.95]), np.array([4.0, 6.0, 5.95]))
    assert np.allclose(m[:, 0], [0.0, 1.0, 0.5], atol=1e-9)


# ── Syncopation ──────────────────────────────────────────────────────────────


def test_syncopation_order():
    """Four-on-the-floor < off-beat pattern."""
    w = metrical_weights(4, 4)
    four = np.zeros(16, bool)
    four[[0, 4, 8, 12]] = True
    off = np.zeros(16, bool)
    off[[2, 6, 10, 14]] = True
    assert syncopation(four, w) == 0.0
    assert syncopation(off, w) > 0.5


# ── Labels / genres ──────────────────────────────────────────────────────────


def test_parse_labels_formats():
    """Beat lists as times, [t, pos] pairs and dicts."""
    b, d, g = parse_labels({"genre": "house", "beats": [[0.0, 1], [0.5, 2], [1.0, 3], [1.5, 4], [2.0, 1]]})
    assert g == "house" and len(b) == 5 and np.allclose(d, [0.0, 2.0])
    b, d, _ = parse_labels({"beats": [{"time": 0.0, "beat": 1}, {"time": 0.5, "beat": 2}], "downbeats": [0.0]})
    assert np.allclose(b, [0.0, 0.5]) and np.allclose(d, [0.0])
    b, d, _ = parse_labels({"beats": [0.0, 0.5]})
    assert d is None
    # pmgen-labels/1 layout
    b, d, g = parse_labels({"track": {"genre": "band"}, "beats": {"t": [0.1, 0.6, 1.1]}, "downbeats": {"t": [0.1]}})
    assert g == "band" and len(b) == 3 and np.allclose(d, [0.1])


def test_harmonix_mapping():
    """Spot checks of the Harmonix genre mapping."""
    assert harmonix_keys("Dance/Electronic", 128) == ("house", "techno")
    assert harmonix_keys("Dance/Electronic", 174) == ("dnb",)
    assert harmonix_keys("Rock", 120) == ("band",)
    assert harmonix_keys("Reggaeton", 95) == ()


# ── Distances ────────────────────────────────────────────────────────────────


def test_js_and_frechet():
    """JS is 0 for equal and 1 for disjoint histograms; Frechet ~0 for one sample."""
    p = np.array([0.5, 0.5, 0.0])
    assert js_divergence(p, p) < 1e-9
    assert abs(js_divergence(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) - 1.0) < 1e-6
    x = np.random.default_rng(0).standard_normal((200, 3))
    assert frechet(x, x) < 1e-3
    assert frechet(x, x + 2.0) > 10.0


# ── Transforms ───────────────────────────────────────────────────────────────


def _toy_track(n_bars: int = 32, bpm: float = 120.0) -> TrackData:
    """Mel whose content encodes the bar index (to verify bar shuffling)."""
    spb = 60.0 / bpm
    beats = np.arange(n_bars * 4 + 1) * spb
    T = int(beats[-1] * fe.MEL_FPS) + 5
    mel = np.zeros((T, 80), np.float32)
    t = np.arange(T) / fe.MEL_FPS
    mel[:, 0] = np.floor(t / (4 * spb))  # bar index as a "feature"
    return TrackData(mel, beats, beats[::4], "gt")


def test_shuffle_and_loop():
    """Shuffle keeps the bar count and permutes bar contents; loop4 repeats 4 bars."""
    td = _toy_track()
    sh = apply_transform(td, "shuffle0")
    assert sh.grid is not None and abs(sh.grid.n_bars - td.grid.n_bars) <= 1
    bars = window_mean(sh.mel[:, :1], fe.MEL_FPS, sh.grid.bar_t0 + 0.3, sh.grid.bar_t1 - 0.3)[:, 0]
    assert not np.allclose(bars, np.sort(bars))  # order changed
    lp = apply_transform(td, "loop4")
    lb = window_mean(lp.mel[:, :1], fe.MEL_FPS, lp.grid.bar_t0 + 0.3, lp.grid.bar_t1 - 0.3)[:, 0]
    assert len(np.unique(np.round(lb))) == 4
