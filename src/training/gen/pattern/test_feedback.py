"""Tests of the feedback format, storage and scoring."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

from gen.pattern import feedback as FB

FPS = 20.0


def doc() -> dict:
    """A document as the browser sends it."""
    return {"rating": 4, "comment": "gut", "items": [
        {"id": "a", "kind": "event", "verdict": "ok", "type": "switch", "t": 10.0, "prob": 0.8, "model": "m1"},
        {"id": "b", "kind": "event", "verdict": "wrong", "type": "enter", "t": 20.0},
        {"id": "c", "kind": "missing", "type": "leave", "t": 30.0},
        {"id": "d", "kind": "span", "verdict": "tension", "t0": 40.0, "t1": 50.0},
        {"id": "e", "kind": "span", "verdict": "no_tension", "t0": 60.0, "t1": 70.0},
    ]}


def tension_curve() -> np.ndarray:
    """Flat 0.1 with a ramp to 0.9 between 40 and 50 s."""
    t = np.full(int(80 * FPS), 0.1)
    t[int(40 * FPS) : int(50 * FPS)] = np.linspace(0.2, 0.9, int(10 * FPS))
    return t


def test_roundtrip_is_atomic_and_stable(tmp_path) -> None:
    """save -> load returns the same judgements; no temp files stay behind."""
    stored = FB.save(tmp_path, "01-techno", doc())
    again = FB.load(tmp_path, "01-techno")
    assert again == stored and again["schema"] == FB.SCHEMA and again["rating"] == 4 and len(again["items"]) == 5
    assert again["items"][0] == {"id": "a", "kind": "event", "verdict": "ok", "type": "switch", "t": 10.0, "prob": 0.8, "model": "m1"}
    assert [p.name for p in tmp_path.iterdir()] == ["01-techno.json"]
    assert FB.load(tmp_path, "unknown")["items"] == []


def test_validation_rejects_bad_input(tmp_path) -> None:
    """Unknown types, verdicts, ratings and path-like track ids are refused."""
    for bad in ({"rating": 9}, {"items": [{"kind": "event", "verdict": "maybe", "type": "switch", "t": 1}]},
                {"items": [{"kind": "missing", "type": "kick", "t": 1}]}, {"items": [{"kind": "span", "verdict": "tension", "t0": 5, "t1": 2}]}):
        with pytest.raises(ValueError):
            FB.validate(bad, "x")
    with pytest.raises(ValueError):
        FB.save(tmp_path, "../evil", doc())


def test_scoring_a_perfect_and_a_bad_version() -> None:
    """A version that keeps the good event, drops the wrong one and finds the missing one agrees with everything."""
    d = FB.validate(doc(), "x")
    good = {"switch": np.array([10.3]), "enter": np.array([5.0]), "leave": np.array([28.5])}
    rows = FB.score_track(d, good, tension_curve(), FPS)
    assert all(r["agree"] for r in rows) and FB.summarize(rows)["all"] == {"n": 5, "agree": 5, "rate": 1.0}
    # The opposite version: lost the good event, still has the wrong one, misses the missing one, no tension anywhere.
    bad = {"switch": np.array([12.0]), "enter": np.array([20.2]), "leave": np.array([31.5])}
    rows = FB.score_track(d, bad, np.full(int(80 * FPS), 0.1), FPS)
    s = FB.summarize(rows)
    assert [r["agree"] for r in rows] == [False, False, False, False, True]
    assert s["event:ok switch"]["rate"] == 0.0 and s["missing"]["rate"] == 0.0 and s["span:no_tension"]["rate"] == 1.0


def test_missing_window_is_asymmetric() -> None:
    """The user clicks after he heard it: an event up to 2.5 s before counts, one 1.5 s after does not."""
    d = FB.validate({"items": [{"kind": "missing", "type": "switch", "t": 30.0}]}, "x")
    assert FB.score_track(d, {"switch": np.array([27.6])}, np.zeros(10), FPS)[0]["agree"]
    assert not FB.score_track(d, {"switch": np.array([31.5])}, np.zeros(10), FPS)[0]["agree"]
