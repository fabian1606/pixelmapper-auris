"""Feature and discriminator tests on synthesised audio / feature fixtures.
Uses the ground-truth grid (no beat tracker) so the tests stay fast."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gen.realism import frontend as fe  # noqa: E402
from gen.realism.dataset import Row, Side, feature_space  # noqa: E402
from gen.realism.discrim import discriminate  # noqa: E402
from gen.realism.fakes import SR_OUT, synth_track  # noqa: E402
from gen.realism.feats import compute_all  # noqa: E402
from gen.realism.sources import parse_labels  # noqa: E402
from gen.realism.trackdata import TrackData  # noqa: E402


def _track(jitter_ms: float = 0.0, genre: str = "house") -> TrackData:
    """Synthesised 70 s loop track as TrackData with its ground-truth grid."""
    y, lab = synth_track(genre, seed=3, dur=70.0, jitter_ms=jitter_ms)
    b, d, _ = parse_labels(lab)
    y22 = fe.resample_22k(y.astype(np.float64), SR_OUT)
    return TrackData(fe.audio_mel(y.astype(np.float64), SR_OUT), b, d, "gt", hr=fe.hr_onset_bands(y22), chroma=fe.chroma(y22))


@pytest.fixture(scope="module")
def clean():
    """Features of a perfectly quantised track."""
    return compute_all(_track(0.0))


@pytest.fixture(scope="module")
def jittered():
    """Features of the same track with 15 ms timing noise."""
    return compute_all(_track(15.0))


def test_kick_positions(clean):
    """House kick on 1, 5, 9, 13: the sub band histogram peaks there."""
    h = clean["a.pos16.sub"]
    assert set(np.argsort(h)[-4:]) == {0, 4, 8, 12}


def test_microtiming_sensitivity(clean, jittered):
    """Quantised audio has a tiny spread; 15 ms hat jitter is measured in the
    high band (the sub band also holds the unjittered bass, so it moves less)."""
    assert clean["a.mt.spread.sub"] < 6.0 and clean["a.mt.spread.high"] < 6.0
    assert jittered["a.mt.spread.high"] > 2.0 * clean["a.mt.spread.high"]
    assert 6.0 < jittered["a.mt.spread.high"] < 30.0


def test_loop_is_repetitive(clean):
    """A copy-paste loop: high bar similarity, many near-copies."""
    assert clean["m.ssim.lag4"] > 0.8
    assert clean["m.ssim.copies"] > 0.5


def test_feature_keys_present(clean):
    """Every registered statistic group produced output on a 70 s track."""
    for k in ("m.tempo.bpm", "m.pos16.sub", "m.sync.sub", "m.ssim.lag1", "m.layers.mean", "m.loud.range",
              "a.chord.per_bar", "a.mt.hist", "a.density.sub", "m.nov.peak_rate"):
        assert k in clean, k
    assert abs(clean["m.tempo.bpm"] - 124) < 5


# ── Discriminator ────────────────────────────────────────────────────────────


def _side(name: str, n: int, shift: float, rng) -> Side:
    """Synthetic feature rows: 'x' differs by `shift`, 'noise' is identical."""
    rows = []
    for i in range(n):
        f = {"m.x": float(rng.normal(shift, 1.0)), "m.noise": float(rng.normal()),
             "m.h": np.array([0.5, 0.5]) + rng.normal(0, 0.01, 2)}
        rows.append(Row(f"{name}/{i}", name, ("house",), f"{name}:{i}", None, "v", f, [], None))
    return Side(name, rows)


def test_discriminator_null_and_signal():
    """Same distribution -> chance; shifted feature -> detected and ranked first."""
    rng = np.random.default_rng(0)
    a, b = _side("a", 60, 0.0, rng), _side("b", 60, 0.0, rng)
    r = discriminate(a, b, feature_space([a, b]), n_null=5)
    assert r["best_accuracy"] < 0.7
    a2 = _side("a2", 60, 2.5, rng)
    r = discriminate(a2, b, feature_space([a2, b]), n_null=5)
    assert r["best_accuracy"] > 0.85
    assert r["giveaways"][0]["feature"] == "m.x" and r["giveaways"][0]["effect_size"] > 0
