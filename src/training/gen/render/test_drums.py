"""Tests of the drum synth engine, drum presets and the sampler engine.

Fast (< 20 s): short layers, a fake in-memory sample library.
Run: $PY -m pytest src/training/gen/render/test_drums.py -q
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from gen.render.engines import get_engine
from gen.render.engines.base import RenderContext
from gen.render.engines.drums import render_voice
from gen.render.presets import STYLES
from gen.render.presets_drums import drum_synth_preset, make_drum_preset
from gen.render.presets_sampler import sampler_preset
from gen.render.drum_test_fakes import FakeLibrary, centroid, decay_s
from gen.score import DRUM_ROLES, Note

SR = 44100
PERCUSSIVE = DRUM_ROLES  # every drum role has a struck onset


def ctx_for(n_s: float, layer: str = "drums.x", seed: int = 1, library=None, style: str = "house") -> RenderContext:
    """Render context of `n_s` seconds."""
    return RenderContext(sr=SR, n=int(n_s * SR), tempo_bpm=120.0, style=style, layer_id=layer,
                         score_seed=seed, rng=np.random.default_rng(seed), library=library)


def hit(t: float, vel: float = 1.0, tags=None, pitch: int = 60) -> Note:
    """One drum note."""
    return Note(t=t, dur=0.1, pitch=pitch, vel=vel, grid_t=t, tags=list(tags or []))


def one_shot(role: str, style: str, seed: int = 0, vel: float = 1.0, tags=None) -> np.ndarray:
    """Single synth hit at t = 0 (mono-mixed), via the engine."""
    pr = drum_synth_preset(role, style, np.random.default_rng(seed))
    pr["role"] = role
    out = get_engine("drum_synth")(pr, [hit(0.0, vel, tags)], ctx_for(5.0, f"drums.{role}"))
    return out.mean(axis=1)


# ── Drum synth: hygiene ─────────────────────────────────────────────────────


@pytest.mark.parametrize("role", DRUM_ROLES)
def test_every_role_clean_single_hit(role):
    """Finite, peak ~0.5 at vel 1, no DC, ends at ~0, for several styles."""
    for style in STYLES:
        for seed in range(2):
            pr = drum_synth_preset(role, style, np.random.default_rng(seed))
            x = render_voice(pr["params"], 1.0, 0, 0, SR, np.random.default_rng(seed))
            assert np.all(np.isfinite(x))
            assert 0.45 <= np.max(np.abs(x)) <= 0.55
            m = x if x.ndim == 1 else x.mean(axis=1)
            assert abs(m.mean()) < 0.01 * np.max(np.abs(m)) + 1e-4
            assert np.max(np.abs(x[-8:])) < 1e-3


@pytest.mark.parametrize("role", PERCUSSIVE)
def test_onset_energy_at_note_start(role):
    """Energy in the 10 ms after each onset >> 10 ms before (sparse hits)."""
    pr = make_drum_preset(role, "pop", np.random.default_rng(3))
    pr["role"] = role
    times = [0.5, 2.0, 3.5]
    out = get_engine(pr["engine"])(pr, [hit(t, 0.9) for t in times], ctx_for(6.0, f"drums.{role}")).mean(axis=1)
    w = int(0.01 * SR)
    for t in times:
        s = int(round(t * SR))
        after = np.sum(out[s:s + w] ** 2)
        before = np.sum(out[s - w:s] ** 2)
        assert after > 10 * before + 1e-9, (role, t, after, before)
        # The transient is right at the onset sample (first ms carries energy).
        assert np.max(np.abs(out[s:s + int(0.001 * SR)])) > 0.02 * np.max(np.abs(out[s:s + w]))


def test_clap_first_burst_at_zero():
    """Clap: the first noise burst starts at sample 0."""
    x = one_shot("clap", "house")
    assert np.max(np.abs(x[:int(0.002 * SR)])) > 0.3 * np.max(np.abs(x))


# ── Drum synth: timbre plausibility ─────────────────────────────────────────


def test_spectral_centroids_and_decays():
    """Hats bright, kicks dark, 808 tails long, cymbals long, closed hats short."""
    for style in STYLES:
        for seed in range(3):
            assert centroid(one_shot("hat_closed", style, seed), SR) > 6000
            assert centroid(one_shot("hat_open", style, seed), SR) > 6000
            assert centroid(one_shot("kick", style, seed), SR) < 200
            assert decay_s(one_shot("hat_closed", style, seed), SR) < 0.15
            assert decay_s(one_shot("crash", style, seed), SR) > 0.5
    for seed in range(5):
        pr = drum_synth_preset("kick", "hiphop", np.random.default_rng(seed))
        if pr["params"].get("decay", 0) >= 0.8:  # an 808 kick
            x = render_voice(pr["params"], 1.0, 0, 0, SR, np.random.default_rng(0))
            assert 0.3 <= decay_s(x, SR) <= 2.0


def test_velocity_and_tags_change_level_and_brightness():
    """Lower velocity -> quieter and darker; ghost darker than plain; accent louder."""
    loud = one_shot("snare", "band", vel=1.0)
    soft = one_shot("snare", "band", vel=0.4)
    assert np.max(np.abs(soft)) < 0.5 * np.max(np.abs(loud))
    assert centroid(soft, SR) < centroid(loud, SR)
    ghost = one_shot("snare", "band", vel=0.4, tags=["ghost"])
    assert centroid(ghost, SR) < centroid(soft, SR)
    acc = one_shot("snare", "band", vel=0.9, tags=["accent"])
    assert np.max(np.abs(acc)) > np.max(np.abs(one_shot("snare", "band", vel=0.9)))


def test_round_robin_variation_and_determinism():
    """Repeated equal hits differ slightly; the whole render is deterministic."""
    pr = drum_synth_preset("snare", "band", np.random.default_rng(1))
    pr["role"] = "snare"
    notes = [hit(0.5 * i + 0.1, 0.8) for i in range(6)]
    a = get_engine("drum_synth")(pr, notes, ctx_for(4.0))
    b = get_engine("drum_synth")(pr, notes, ctx_for(4.0))
    assert np.array_equal(a, b)
    s0, s1 = int(0.1 * SR), int(0.6 * SR)
    w = int(0.2 * SR)
    assert not np.allclose(a[s0:s0 + w], a[s1:s1 + w])


def test_choke_cuts_808_tail():
    """With choke, the previous hit is silent shortly after the next onset."""
    pr = drum_synth_preset("kick", "hiphop", np.random.default_rng(0))
    pr["params"].update(choke=True, decay=1.5, voice="kick")
    out = get_engine("drum_synth")(pr, [hit(0.1), hit(0.4, 0.0001)], ctx_for(3.0)).mean(axis=1)
    s = int(0.4 * SR) + int(0.006 * SR)
    assert np.max(np.abs(out[s:s + 2000])) < 1e-3


def test_long_dense_layer_is_fast():
    """2 minutes of 16th closed hats (~960 hits) render well under a second."""
    pr = drum_synth_preset("hat_closed", "techno", np.random.default_rng(0))
    pr["role"] = "hat_closed"
    rng = np.random.default_rng(0)
    notes = [hit(i * 0.125 + 0.01, float(rng.uniform(0.4, 1.0))) for i in range(960)]
    t0 = time.time()
    out = get_engine("drum_synth")(pr, notes, ctx_for(121.0))
    assert time.time() - t0 < 1.5
    assert np.all(np.isfinite(out))


# ── Presets ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("style", STYLES)
def test_make_drum_preset_shapes(style):
    """Every role gets a JSON-able preset with a name; sampler presets carry a synth fallback."""
    import json

    for role in DRUM_ROLES:
        for seed in range(4):
            pr = make_drum_preset(role, style, np.random.default_rng(seed))
            json.dumps(pr)
            assert pr["engine"] in ("drum_synth", "sampler") and pr["name"]
            if pr["engine"] == "sampler":
                assert pr["fallback"]["engine"] == "drum_synth"


# ── Sampler ─────────────────────────────────────────────────────────────────


def _sampler(role: str, styles, pool: int = 3, **kw) -> dict:
    """Sampler preset for tests (synth fallback)."""
    fb = drum_synth_preset(role, "house", np.random.default_rng(0))
    return sampler_preset({"mode": "drum", "role": role, "styles": styles}, fb, np.random.default_rng(0),
                          pool=pool, use_kit=True, **kw)


class _Broken:
    """Library whose every call raises."""

    def kits(self, *a, **k):
        raise RuntimeError("broken")

    list = instruments = kits


@pytest.mark.parametrize("lib", [None, FakeLibrary(empty=True), _Broken()])
def test_sampler_falls_back(lib):
    """No library / no samples / exceptions -> fallback synth renders."""
    ctx = ctx_for(2.0, library=lib)
    out = get_engine("sampler")(_sampler("kick", ["electronic-909"]), [hit(0.2)], ctx)
    assert ctx.info["sampler"] == "fallback"
    assert 0.3 < np.max(np.abs(out)) < 0.7


def test_sampler_plays_trimmed_samples_from_one_kit():
    """Samples: onset at sample 0 even with leading silence, peak ~0.5,
    kick and snare layers of one track come from the same kit."""
    lib = FakeLibrary()
    kits = set()
    for role in ("kick", "snare"):
        ctx = ctx_for(2.0, layer=f"drums.{role}", seed=7, library=lib)
        out = get_engine("sampler")(_sampler(role, ["electronic-909"]), [hit(0.5), hit(1.0, 0.5)], ctx)
        assert ctx.info["sampler"] == "samples" and ctx.info["samples"]
        kits.add(ctx.info["kit"])
        m = out.mean(axis=1)
        s = int(0.5 * SR)
        assert np.max(np.abs(m[s - 400:s])) < 1e-6  # nothing before the onset
        assert np.max(np.abs(m[s:s + 44])) > 0.1  # transient within 1 ms of the onset
        assert 0.4 < np.max(np.abs(m[s:s + 4000])) < 0.6
        assert np.max(np.abs(m[int(1.0 * SR):])) < 0.5 * np.max(np.abs(m[s:s + 4000]))
    assert len(kits) == 1


def test_sampler_pitched_repitches():
    """Pitched mode: a note a fifth above the root plays ~1.5x the frequency."""
    lib = FakeLibrary()
    fb = drum_synth_preset("perc", "pop", np.random.default_rng(0))
    pr = sampler_preset({"mode": "pitched", "family": "piano"}, fb, np.random.default_rng(0), release_s=0.1)
    ctx = ctx_for(2.0, library=lib)
    out = get_engine("sampler")(pr, [Note(t=0.1, dur=0.5, pitch=67, vel=0.8, grid_t=0.1)], ctx)
    assert ctx.info["sampler"] == "samples"
    seg = out[int(0.15 * SR):int(0.55 * SR), 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / SR)[np.argmax(spec)]
    assert abs(f - 261.63 * 2 ** (7 / 12)) < 6.0
    assert np.max(np.abs(out[int(0.75 * SR):])) < 1e-6  # released after dur + release
