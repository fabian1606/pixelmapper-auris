"""End-to-end renderer tests (stems/premaster/mix contract, timing, determinism).

Run: $PY -m pytest src/training/gen/render/test_render.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from gen.render.mixer import render_score  # noqa: E402
from gen.render.testing import make_test_score  # noqa: E402
from gen.score import ALL_ROLES, DRUM_ROLES  # noqa: E402

# Roles with a sharp attack where the onset energy test applies.
PERCUSSIVE = set(DRUM_ROLES) | {"pluck", "piano", "guitar_riff", "fx_impact"}


@pytest.fixture(scope="module")
def all_role_render():
    """One render of a score containing every role (synthesis only)."""
    score = make_test_score(seed=7, style="pop", roles=list(ALL_ROLES), bars=4, bpm=110.0)
    return score, render_score(score, library=False)


def test_lengths_and_sum(all_role_render):
    """Output length, dtype, and premaster == exact sum of stems."""
    score, res = all_role_render
    n = int(round(score.duration_s * score.sr))
    assert res.mix.shape == (n, 2) and res.premaster.shape == (n, 2)
    acc = np.zeros((n, 2))
    for lay in score.layers:
        st = res.stems[lay.id]
        assert st.shape == (n, 2) and st.dtype == np.float32
        acc += st
    assert np.array_equal(acc.astype(np.float32), res.premaster)


def test_finite_and_no_clipping(all_role_render):
    """No NaN/inf anywhere, master never exceeds 0 dBFS, no DC in the mix."""
    _, res = all_role_render
    for st in res.stems.values():
        assert np.isfinite(st).all()
    assert np.isfinite(res.mix).all()
    assert np.abs(res.mix).max() <= 1.0
    assert abs(float(res.mix.mean())) < 1e-3
    assert res.master_info["peak_db"] <= 0.0


def test_every_layer_sounds(all_role_render):
    """Every layer with notes produces a non-silent stem."""
    score, res = all_role_render
    for lay in score.layers:
        if lay.notes:
            assert np.abs(res.stems[lay.id]).max() > 1e-4, lay.id


def test_onset_energy(all_role_render):
    """Percussive roles: energy in the 10 ms after each onset is well above
    the 10 ms before (checked on the dry-ish stem, isolated hits only)."""
    score, res = all_role_render
    sr = score.sr
    w = int(0.01 * sr)
    for lay in score.layers:
        if lay.role not in PERCUSSIVE or not lay.notes:
            continue
        x = res.stems[lay.id].astype(np.float64).sum(axis=1)
        ts = sorted(nt.t for nt in lay.notes)
        ok = tot = 0
        for i, t in enumerate(ts):
            # Only hits isolated from their neighbours by >= 60 ms.
            if (i > 0 and t - ts[i - 1] < 0.06) or (i + 1 < len(ts) and ts[i + 1] - t < 0.01):
                continue
            s = int(round(t * sr))
            if s < w or s + w > len(x):
                continue
            pre = np.sum(x[s - w:s] ** 2) + 1e-12
            post = np.sum(x[s:s + w] ** 2)
            tot += 1
            ok += post > 4.0 * pre
        assert tot == 0 or ok / tot >= 0.9, (lay.id, ok, tot)


def test_onset_exact_sample():
    """A lone kick: the first sample above -40 dB of peak is at round(t*sr)."""
    score = make_test_score(seed=3, style="techno", roles=["kick"], bars=1)
    lay = score.layers[0]
    lay.notes = lay.notes[:1]
    lay.notes[0].t = 0.5004
    lay.instrument["preset"]["fx"]["reverb"]["send"] = 0.0
    res = render_score(score, library=False)
    x = np.abs(res.stems[lay.id]).max(axis=1)
    first = int(np.argmax(x > x.max() * 0.01))
    s = int(round(0.5004 * score.sr))
    # Nothing before the onset; a sine body starting at phase 0 may need
    # a couple of samples to exceed -40 dB, hence the 3-sample tolerance.
    assert s <= first <= s + 3, (first, s)


def test_determinism():
    """Same score -> identical bytes."""
    a = render_score(make_test_score(seed=11, style="dnb", bars=2), library=False)
    b = render_score(make_test_score(seed=11, style="dnb", bars=2), library=False)
    assert a.mix.tobytes() == b.mix.tobytes()
    for k in a.stems:
        assert a.stems[k].tobytes() == b.stems[k].tobytes()
