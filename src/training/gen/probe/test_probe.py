"""Tests of the probe pipeline (run: $PY -m pytest src/training/gen/probe -q)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import torch

from gen.probe.common import FPS
from gen.probe.gen_labels import impulses, parse_labels
from gen.probe.probe_data import real_subset
from gen.probe.probe_metrics import bootstrap_ci, summarize, track_counts
from gen.probe.probe_model import build_probe


def test_probe_is_causal() -> None:
    """Changing future frames never changes past outputs."""
    torch.manual_seed(0)
    m = build_probe("tiny").eval()
    x = torch.randn(1, 400, 80).abs()
    y = x.clone()
    y[:, 300:] += 5.0
    a, b = m(x), m(y)
    for k in a:
        assert torch.allclose(a[k][:, :300], b[k][:, :300], atol=1e-5)
        assert not torch.allclose(a[k][:, 300:], b[k][:, 300:])


def test_parse_labels_sections_and_edges() -> None:
    """Section starts become boundaries except t=0 and the end; dict and pair formats."""
    lab = {"beat_times": [0.5, 1.0], "downbeat_times": [0.5],
           "sections": [{"start": 0.0, "label": "intro"}, {"start": 10.0, "label": "a"},
                        [20.0, "b"], {"start": 29.9, "label": "end"}]}
    ev = parse_labels(lab, 30.0, "house_000000001")
    assert ev.boundaries.tolist() == [10.0, 20.0]
    assert ev.genre == "house"
    assert abs(ev.bpm - 120.0) < 1e-6


def test_impulses_nearest_frame() -> None:
    """Event at time t lands on frame round(t * FPS); outside events dropped."""
    imp = impulses(np.array([1.0, 99.0]), 100)
    assert imp.sum() == 1 and imp[round(FPS)] == 1


def test_metrics_perfect_prediction() -> None:
    """A probability spike on every label gives F = 1 for all metrics."""
    ref = {k: np.zeros(2000, np.uint8) for k in ("beat", "downbeat", "boundary")}
    ref["beat"][::20] = 1
    ref["downbeat"][::80] = 1
    ref["boundary"][[500, 1200]] = 1
    prob = {k: v.astype(np.float64) for k, v in ref.items()}
    s = summarize([track_counts(prob, ref)], n_boot=10)
    for m in ("beat_f", "downbeat_f", "boundary_f_05s", "boundary_f_3s"):
        assert s[m]["mean"] == 1.0 and s[m]["pooled"] == 1.0


def test_bootstrap_and_subsets() -> None:
    """CI contains the mean; real subsets are nested and deterministic."""
    v = np.linspace(0, 1, 50)
    lo, hi = bootstrap_ci(v, 500)
    assert lo < v.mean() < hi
    names = [f"t{i:03d}" for i in range(200)]
    s10, s25 = real_subset(names, 0.1, 0), real_subset(names, 0.25, 0)
    assert len(s10) == 20 and set(s10) <= set(s25) and s10 == real_subset(names, 0.1, 0)
