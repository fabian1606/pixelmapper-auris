"""Fast tests of the guitar, vocal and fx engines and their presets."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gen.render.engines import fx, guitar, guitar_amp, vocal
from gen.render.engines.base import RenderContext
from gen.render.presets import STYLES, make_preset
from gen.score import Note

SR = 44100
MISC = ("guitar_strum", "guitar_riff", "vocal", "fx_riser", "fx_downlifter", "fx_impact", "fx_noise_sweep")


def ctx(seconds: float, style: str = "pop", seed: int = 1) -> RenderContext:
    """Render context of the given length."""
    return RenderContext(sr=SR, n=int(seconds * SR), tempo_bpm=120.0, style=style, layer_id="test.layer",
                         score_seed=seed, rng=np.random.default_rng(seed))


def note(t: float, dur: float, pitch: int, vel: float = 1.0, tags=None) -> Note:
    """Shorthand note constructor."""
    return Note(t=t, dur=dur, pitch=pitch, vel=vel, grid_t=t, tags=list(tags or []))


def f0_cents(y: np.ndarray, f_ref: float) -> float:
    """Deviation (cents) of the spectral peak near f_ref (zero-padded FFT + parabolic)."""
    n = y.shape[0] * 16
    spec = np.abs(np.fft.rfft(y * np.hanning(y.shape[0]), n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    k = int(np.argmax(spec * ((fr > f_ref * 0.95) & (fr < f_ref * 1.05))))
    a, b, c = np.log(spec[k - 1:k + 2])
    fe = (k + 0.5 * (a - c) / (a - 2 * b + c)) * SR / n
    return 1200 * np.log2(fe / f_ref)


def centroid(y: np.ndarray) -> float:
    """Spectral centroid (Hz)."""
    s = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(y.shape[0], 1 / SR)
    return float(np.sum(f * s) / np.sum(s))


GTR = {"t60": 4.0, "t60_exp": 0.5, "t60_hi": 0.4, "hardness": 0.6, "pick_pos": 0.13, "pickup_pos": 0.0,
       "release_s": 0.08, "detune_cents": 0.0, "vel_gamma": 1.5, "mute_amount": 0.0, "mute_t60": 0.12,
       "body": "acoustic", "amp": "none", "body_size": 1.0, "body_mix": 0.7}


# ── Presets ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("role", MISC)
def test_presets_all_styles(role):
    """Every role/style gives a JSON-serialisable, deterministic preset."""
    for st in STYLES:
        a = make_preset(role, st, np.random.default_rng(5))
        b = make_preset(role, st, np.random.default_rng(5))
        assert json.dumps(a) == json.dumps(b)
        assert a["engine"] in ("guitar", "vocal", "fx", "sampler") and a["name"]


@pytest.mark.parametrize("role", MISC)
def test_random_presets_render_clean(role):
    """Random presets render without NaN, DC or runaway levels."""
    for seed in range(3):
        st = STYLES[seed * 2 % len(STYLES)]
        pr = make_preset(role, st, np.random.default_rng(seed))
        while pr["engine"] == "sampler":  # sampled guitar / voice / melody instrument: test the synth fallback
            pr = pr["fallback"]
        ns = [note(0.2, 1.0, 60, 0.9), note(1.4, 0.5, 64, 0.7, ["strum"]), note(2.0, 1.0, 67, 1.0)]
        mod = {"guitar": guitar, "vocal": vocal, "fx": fx}[pr["engine"]]
        y = mod.render(pr, ns, ctx(8.0, st, seed))
        assert y.shape == (8 * SR, 2) and np.all(np.isfinite(y))
        assert abs(y.mean()) < 1e-3 and 0.05 < np.abs(y).max() < 1.5


# ── Guitar ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("pitch", [40, 52, 64, 76, 86])
def test_guitar_tuning(pitch):
    """KS strings are in tune within +-5 cents (detune off)."""
    y = guitar.render({"params": GTR}, [note(0.0, 2.0, pitch)], ctx(2.0))[:, 0]
    f = 440 * 2 ** ((pitch - 69) / 12)
    assert abs(f0_cents(y[int(0.3 * SR):int(1.5 * SR)], f)) < 5.0


@pytest.mark.parametrize("amp", ["none", "clean", "crunch", "distorted"])
def test_guitar_timing_and_level(amp):
    """Energy at the onset sample, single note peaks ~0.5, no click at the end."""
    p = {**GTR, "amp": amp, "body": "acoustic" if amp == "none" else "electric", "pickup_pos": 0.1,
         "pre_gain_db": {"none": 0, "clean": 4, "crunch": 20, "distorted": 34}[amp]}
    y = guitar.render({"params": p}, [note(0.5, 0.6, 52)], ctx(2.0))[:, 0]
    s = int(round(0.5 * SR))
    # Nothing before the onset (the oversampler's linear-phase FIR pre-rings
    # at about -70 dB within ~1 ms; inaudible, onset not shifted).
    assert np.max(np.abs(y[:s - 2])) < 5e-4
    assert np.max(np.abs(y[s:s + int(0.002 * SR)])) > 0.1 * np.max(np.abs(y))
    # ~0.5 within +-3 dB (pitch-dependent cab/pickup colour, random pick noise).
    assert 0.35 < np.max(np.abs(y)) < 0.7
    end = s + int((0.6 + 0.2) * SR)
    assert np.max(np.abs(y[end:])) < 0.01  # damped after dur + release


def test_guitar_velocity_and_mute():
    """Soft notes are quieter and darker; palm mutes decay much faster."""
    c = ctx(3.0)
    loud = guitar.render({"params": GTR}, [note(0.0, 2.0, 52, 1.0)], c)[:, 0]
    soft = guitar.render({"params": GTR}, [note(0.0, 2.0, 52, 0.3)], c)[:, 0]
    assert np.abs(soft).max() < 0.4 * np.abs(loud).max()
    w = slice(0, int(0.15 * SR))
    assert centroid(soft[w]) < centroid(loud[w])
    muted = guitar.render({"params": GTR}, [note(0.0, 2.0, 52, 1.0, ["palm_mute"])], c)[:, 0]
    late = slice(int(0.4 * SR), int(0.6 * SR))
    assert np.abs(muted[late]).max() < 0.05 * np.abs(loud[late]).max()


def test_guitar_amp_aliasing():
    """High note through high gain: inharmonic energy < 5 kHz is < -35 dB."""
    f0 = 1318.5
    x = 0.5 * np.sin(2 * np.pi * f0 * np.arange(SR) / SR)
    y = guitar_amp.drive_stage(guitar_amp.pre_eq(x, SR, "distorted", 4.0), SR, "distorted", 38.0)
    seg = y[SR // 4:] * np.hanning(SR - SR // 4)
    spec = np.abs(np.fft.rfft(seg)) ** 2
    fr = np.fft.rfftfreq(seg.shape[0], 1 / SR)
    harm = np.abs(fr - np.round(fr / f0) * f0) < 4
    band = fr < 5000
    assert 10 * np.log10(spec[band & ~harm].sum() / spec[band & harm].sum()) < -35.0


# ── Vocal ────────────────────────────────────────────────────────────────────

VOX = {"voice": 1.0, "formant_scale": 1.0, "oq": 0.6, "tilt": 0.2, "breath": 0.05, "vowels": ["a"],
       "vowel_mode": "fixed", "vib_depth_cents": 0.0, "jitter_cents": 0.0, "scoop_cents": 0.0,
       "glide_s": 0.08, "attack_s": 0.02, "release_s": 0.1, "vel_gamma": 1.3, "consonant_prob": 0.0}


@pytest.mark.parametrize("pitch", [52, 64, 76])
def test_vocal_pitch_timing_level(pitch):
    """Vocal note: in tune, starts at its onset sample, peaks at 0.5."""
    y = vocal.render({"params": VOX}, [note(0.3, 1.5, pitch)], ctx(2.5))[:, 0]
    s = int(round(0.3 * SR))
    assert np.max(np.abs(y[:s])) < 1e-6 and np.max(np.abs(y[s:s + int(0.03 * SR)])) > 0.01
    assert 0.45 < np.max(np.abs(y)) < 0.55
    assert abs(f0_cents(y[int(0.6 * SR):int(1.6 * SR)], 440 * 2 ** ((pitch - 69) / 12))) < 5.0


def test_vocal_legato_phrase_and_chops():
    """Legato notes form one phrase with a glide; chops are one phrase per note."""
    ns = [note(0.2, 0.5, 64), note(0.7, 0.5, 67), note(1.2, 0.5, 69), note(2.5, 0.4, 64)]
    c = ctx(3.5)
    y = vocal.render({"params": VOX}, ns, c)[:, 0]
    assert c.info["vocal"]["phrases"] == 2
    # Continuous between legato notes (no gap at 0.7 s).
    assert np.abs(y[int(0.69 * SR):int(0.71 * SR)]).max() > 0.05
    c2 = ctx(3.5)
    vocal.render({"params": {**VOX, "chop": True, "attack_s": 0.003, "release_s": 0.03}}, ns, c2)
    assert c2.info["vocal"]["phrases"] == 4


# ── FX ───────────────────────────────────────────────────────────────────────


def _fx_preset(role: str, seed: int = 0) -> dict:
    """Random fx preset of a role."""
    return make_preset(role, "house", np.random.default_rng(seed))


def _rms(y: np.ndarray, a: float, b: float) -> float:
    """RMS of y between a and b seconds."""
    return float(np.sqrt(np.mean(y[int(a * SR):int(b * SR)] ** 2)))


def test_fx_shapes():
    """Riser rises and ends at note end, downlifter falls, impact hits at 0."""
    for seed in range(3):
        y = fx.render(_fx_preset("fx_riser", seed), [note(1.0, 4.0, 60)], ctx(7.0))[:, 0]
        assert _rms(y, 4.5, 4.9) > 4 * _rms(y, 1.0, 1.4)
        assert np.abs(y[int(5.01 * SR):]).max() < 1e-9 and 0.4 < np.abs(y).max() < 0.6
        y = fx.render(_fx_preset("fx_downlifter", seed), [note(1.0, 3.0, 60)], ctx(5.0))[:, 0]
        assert _rms(y, 1.0, 1.3) > 4 * _rms(y, 3.5, 3.9)
        y = fx.render(_fx_preset("fx_impact", seed), [note(1.0, 1.0, 36)], ctx(7.0))[:, 0]
        s = int(SR)
        assert np.abs(y[:s]).max() == 0.0 and np.abs(y[s:s + 44]).max() > 0.02
        assert np.abs(y[s + int(1.0 * SR):]).max() < np.abs(y).max()
    up = {**_fx_preset("fx_noise_sweep"), "params": {"kind": "sweep", "direction": "up", "filter": "bp",
                                                      "f_lo": 300.0, "f_hi": 8000.0, "res": 0.3, "depth_db": -12.0}}
    y = fx.render(up, [note(0.0, 4.0, 60)], ctx(4.0))[:, 0]
    assert centroid(y[int(3.0 * SR):int(3.9 * SR)]) > 2 * centroid(y[int(0.1 * SR):int(1.0 * SR)])


def test_determinism():
    """Same context seed -> identical output."""
    pr = make_preset("guitar_strum", "band", np.random.default_rng(3))
    ns = [note(0.1 + 0.01 * k, 0.5, p, 0.8, ["strum", "down"]) for k, p in enumerate([40, 47, 52, 56, 59, 64])]
    a = guitar.render(pr, ns, ctx(1.5, "band", 9))
    b = guitar.render(pr, ns, ctx(1.5, "band", 9))
    assert np.array_equal(a, b)
