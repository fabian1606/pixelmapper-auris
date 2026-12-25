"""Tests of the composer: determinism, all genres x 50 seeds, speed, basic
musical invariants (run: $PY -m pytest src/training/gen/compose -q)."""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

from gen.compose import GENRES, compose
from gen.score import ALL_ROLES, ROLE_GROUP

N_SEEDS = int(os.environ.get("PMGEN_TEST_SEEDS", "50"))


@pytest.mark.parametrize("genre", GENRES)
def test_deterministic(genre):
    """Same seed -> identical score dict; different seed -> different score."""
    a = compose(genre, 123).to_dict()
    b = compose(genre, 123).to_dict()
    assert a == b
    c = compose(genre, 124).to_dict()
    assert c != a


@pytest.mark.parametrize("genre", GENRES)
def test_many_seeds(genre):
    """Every genre composes for N seeds, < 2 s each, with sane invariants."""
    worst = 0.0
    for seed in range(N_SEEDS):
        t0 = time.process_time()  # CPU time: robust against other jobs loading the machine
        s = compose(genre, seed)
        dt = time.process_time() - t0
        worst = max(worst, dt)
        assert dt < 2.0, (genre, seed, dt)
        assert 85.0 <= s.duration_s <= 320.0, (genre, seed, s.duration_s)
        ids = [lay.id for lay in s.layers]
        assert len(ids) == len(set(ids))
        bt = np.array(s.beat_times)
        assert np.all(np.diff(bt) > 0)
        for lay in s.layers:
            assert lay.role in ALL_ROLES
            assert lay.group == ROLE_GROUP[lay.role], lay.id
            assert lay.instrument["role"] == lay.role and isinstance(lay.instrument["preset"], dict)
            assert lay.notes, lay.id
            for n in lay.notes:
                assert 0.0 <= n.t < s.duration_s and n.dur > 0 and 0.0 < n.vel <= 1.0
                assert 0 <= n.pitch <= 127
            for prm, pts in lay.automation.items():
                ts = [p[0] for p in pts]
                assert ts == sorted(ts), (lay.id, prm)
        # Sections tile the bars.
        bar = 0
        for sec in s.sections:
            assert sec.start_bar == bar
            bar += sec.n_bars
        assert bar == s.meta["n_bars"]
        assert len(s.beat_times) == bar * max(s.beat_in_bar)
    print(f"{genre}: worst compose time {worst:.2f}s")


def test_tempo_ranges():
    """Sampled tempi stay inside the template ranges."""
    lims = {"house": (118, 130), "techno": (120, 145), "dnb": (160, 178), "hiphop": (65, 165),
            "pop": (38, 165), "band": (38, 175)}
    for g in GENRES:
        for seed in range(30):
            s = compose(g, 1000 + seed)
            lo, hi = lims[g]
            assert lo <= s.tempo_bpm <= hi, (g, s.tempo_bpm)


def test_velocity_and_timing_spread():
    """No constant velocities; band feel has human micro-timing, house mostly machine."""
    band = compose("band", 7)
    house = compose("house", 7)
    vb = np.array([n.vel for lay in band.layers for n in lay.notes])
    assert vb.std() > 0.05
    dt_band = np.array([n.t - n.grid_t for lay in band.layers if lay.group != "fx" for n in lay.notes])
    assert 0.004 < np.median(np.abs(dt_band)) < 0.05
    dt_house = np.array([n.t - n.grid_t for lay in house.layers if lay.group == "drums" for n in lay.notes
                         if "strum" not in n.tags])
    sw = house.meta["template"]["swing"]
    if sw == 0.5:
        assert np.median(np.abs(dt_house)) < 0.003
