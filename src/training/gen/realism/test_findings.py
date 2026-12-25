"""Tests of the ranked give-aways (findings.py) on synthetic feature rows."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.realism.dataset import Row, Side, feature_space  # noqa: E402
from gen.realism.findings import genre_findings, outlier_fisher, pooled_test  # noqa: E402
from gen.realism.findings_md import to_markdown  # noqa: E402


def _row(rng, i: int, source: str, shift: float = 0.0, flat_hist: bool = False) -> Row:
    """One track: 10 unit-normal scalars (the first one shifted) + one 16-bin histogram."""
    feats = {f"m.sync.f{j}": float(rng.normal(shift if j == 0 else 0.0, 1.0)) for j in range(10)}
    h = np.ones(16) if flat_hist else 1.0 + np.arange(16) + rng.uniform(0, 2, 16)
    feats["m.pos16.low"] = h / h.sum()
    feats["m.loud.std"] = float(rng.normal(0.0, 1.0))
    return Row(f"{source}/{i}", source, ("house",), f"{source}:{i}", None, "tracked", feats, [], None)


def _sides(n_gen: int, shift: float, flat_hist: bool = False, seed: int = 0) -> tuple[Side, Side, dict]:
    """Generated side (shifted) and a real side of 60 tracks with their shared space."""
    rng = np.random.default_rng(seed)
    ref = Side("real", [_row(rng, i, "real") for i in range(60)])
    gen = Side("gen", [_row(rng, i, "gen", shift, flat_hist) for i in range(n_gen)])
    return gen, ref, feature_space([gen, ref])


def test_shifted_scalar_and_flat_histogram_rank_first():
    """A 4-SD shift and an atypical histogram shape are the top pattern rows, above the family-wise floor."""
    gen, ref, space = _sides(12, shift=4.0, flat_hist=True)
    gf = genre_findings(gen, ref, space)
    top = {f["feature"]: f for f in gf["features"][:2]}
    assert set(top) == {"m.sync.f0", "m.pos16.low"}
    assert top["m.sync.f0"]["z"] > 3 and top["m.sync.f0"]["auc"] > gf["auc_fw"]
    assert top["m.pos16.low"]["auc"] > gf["auc_fw"] and "bar position" in top["m.pos16.low"]["shape"]
    other = [f for f in gf["features"] if f["feature"] not in top]
    assert np.mean([f["auc"] > gf["auc_fw"] for f in other]) < 0.2  # unshifted statistics stay below the floor


def test_real_like_tracks_are_not_flagged():
    """Tracks drawn from the real distribution keep outlier shares and pooled tests at chance."""
    gen, ref, space = _sides(12, shift=0.0)
    gf = genre_findings(gen, ref, space)
    assert not any(f["auc"] > gf["auc_fw"] for f in gf["features"])
    assert outlier_fisher({"house": gf})["pattern"]["p"] > 0.01
    assert all(p["p_bonferroni"] > 0.05 for p in pooled_test({"house": gf}))


def test_single_track_and_markdown():
    """One generated track per genre still yields outlier shares, a pooled table and a document."""
    gen, ref, space = _sides(1, shift=6.0)
    gf = genre_findings(gen, ref, space)
    assert gf["n_gen"] == 1 and gf["features"][0]["feature"] == "m.sync.f0"
    assert gf["features"][0]["tail"] <= 2 / 61
    assert set(gf["outliers"]) == {"pattern", "production"}
    per_genre = {"house": gf}
    fd = {"fma": {"genres": per_genre, "pooled": pooled_test(per_genre), "outlier_fisher": outlier_fisher(per_genre)}}
    md = to_markdown(fd, "t", "smoke")
    assert "PATTERN give-aways" in md and "m.sync.f0" in md and "AUC |" not in md.split("### house")[1]
