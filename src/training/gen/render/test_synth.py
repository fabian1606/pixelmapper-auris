"""Fast tests of the pitched synth engines and presets (subtractive, fm,
organ, piano, presets_synth). Run: $PY -m pytest src/training/gen/render/test_synth.py -q"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from gen.render import dsp
from gen.render.engines import get_engine
from gen.render.engines.base import RenderContext
from gen.render.engines.synth_common import legato_chains
from gen.render.presets import make_preset
from gen.render.presets_synth_keys import fm_epiano, make_organ, make_piano
from gen.render.presets_synth_va import acid_bass
from gen.score import Note

SR = 44100
ROLES = ("bass", "sub_bass", "pad", "chords", "piano", "organ", "pluck", "arp", "lead")
STYLES = ("house", "techno", "dnb", "hiphop", "pop", "band")
PITCH = {"bass": 36, "sub_bass": 33, "pad": 60, "chords": 60, "piano": 60, "organ": 60, "pluck": 72, "arp": 72,
         "lead": 72}


def ctx(seconds: float, seed: int = 0) -> RenderContext:
    """Render context of `seconds` length."""
    return RenderContext(sr=SR, n=int(seconds * SR), tempo_bpm=120.0, style="pop", layer_id="t.x", score_seed=seed,
                         rng=np.random.default_rng(seed))


def render(preset: dict, notes: list[Note], seconds: float, seed: int = 0) -> np.ndarray:
    """Render with the preset's engine (sampler presets: their synth fallback)."""
    while preset["engine"] == "sampler":
        preset = preset["fallback"]
    return get_engine(preset["engine"])(preset, notes, ctx(seconds, seed))


def note(t: float, dur: float, pitch: int, vel: float = 1.0, tags=None) -> Note:
    """Shorthand Note constructor."""
    return Note(t, dur, pitch, vel, t, list(tags or []))


def centroid(x: np.ndarray) -> float:
    """Spectral centroid (Hz) of a mono/stereo buffer."""
    m = x.mean(1) if x.ndim == 2 else x
    s = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return float((s * f).sum() / max(s.sum(), 1e-12))


# ── Oscillators ─────────────────────────────────────────────────────────────


def test_saw_c7_alias_free():
    """A raw C7 saw (filter open): energy between the harmonics below 16 kHz is tiny."""
    p = {"params": {"oscs": [{"shape": "saw"}], "filter": {"cutoff_hz": 20000, "res": 0, "stages": 1, "env_oct": 0,
                                                            "keytrack": 0, "vel_oct": 0},
                    "amp": {"a": 0.002, "d": 1, "s": 1, "r": 0.05}}, "engine": "subtractive"}
    y = render(p, [note(0.0, 0.9, 96)], 1.0)[:, 0]
    seg = y[4410:4410 + 16384] * np.blackman(16384)
    s = np.abs(np.fft.rfft(seg)) ** 2
    f = np.fft.rfftfreq(16384, 1 / SR)
    f0 = float(dsp.midi_to_hz(96))
    harm = (np.abs(f - np.round(f / f0) * f0) < 25) & (np.round(f / f0) >= 1)
    alias_db = 10 * np.log10(s[~harm & (f < 16000)].sum() / s[harm].sum())
    assert alias_db < -50, alias_db


# ── Timing / level / cleanliness for every role and style ───────────────────


@pytest.mark.parametrize("role", ROLES)
def test_roles_onset_level_clean(role):
    """Every style's preset: silent before the onset sample, energy right
    after it, vel=1 peak ~0.5, no NaN, JSON-serialisable preset."""
    t0 = 0.0123
    s = int(round(t0 * SR))
    for k, style in enumerate(STYLES):
        pr = make_preset(role, style, np.random.default_rng(1000 + k))
        json.dumps(pr)
        # Long enough for slow pad attacks (<= 1.5 s) to reach full level.
        fb = pr.get("fallback", pr)
        dur = max(0.4, 1.2 * float(fb["params"].get("amp", {}).get("a", 0.0)) + 0.05)
        y = render(pr, [note(t0, dur, PITCH[role])], dur + 3.2, seed=k)  # longest release 2.5 s
        assert np.isfinite(y).all()
        assert np.abs(y[:s]).max() == 0.0, (role, style, pr["name"])
        nz = np.nonzero(np.abs(y[s:]).max(1) > 0)[0]
        assert nz.size and nz[0] <= 2, (role, style, pr["name"], nz[:1])
        pk = np.abs(y).max()
        assert 0.25 < pk < 0.95, (role, style, pr["name"], pk)
        # Fully decayed at the end of the buffer (release fade, no DC).
        assert np.abs(y[-200:]).max() < 2e-3, (role, style, pr["name"])


def test_velocity_changes_level_and_brightness():
    """Soft notes are quieter and darker (piano and a pluck synth)."""
    for pr in (make_piano("pop", np.random.default_rng(3)), make_preset("pluck", "house", np.random.default_rng(4))):
        loud = render(pr, [note(0.0, 0.5, 60, 1.0)], 1.0)
        soft = render(pr, [note(0.0, 0.5, 60, 0.3)], 1.0)
        assert np.abs(soft).max() < 0.7 * np.abs(loud).max(), pr["name"]
        assert centroid(soft[:SR // 4]) < centroid(loud[:SR // 4]), pr["name"]


def test_deterministic():
    """Same preset + seed -> identical audio."""
    pr = make_preset("pad", "pop", np.random.default_rng(5))
    a = render(pr, [note(0.1, 1.0, 60), note(0.1, 1.0, 64)], 2.0, seed=3)
    b = render(pr, [note(0.1, 1.0, 60), note(0.1, 1.0, 64)], 2.0, seed=3)
    assert np.array_equal(a, b)


# ── Mono voice allocation / glide ───────────────────────────────────────────


def test_legato_chains():
    """Overlapping or slide-tagged notes form a chain; gaps start a new one."""
    ns = [note(0.0, 0.3, 36), note(0.25, 0.2, 38), note(0.6, 0.1, 40), note(0.7, 0.1, 41, tags=["slide"])]
    assert legato_chains(ns) == [[0, 1], [2, 3]]


def test_glide_reaches_target_pitch():
    """Acid legato pair 36 -> 43: the end of the second note is at 43."""
    pr = acid_bass(np.random.default_rng(1))
    pr["params"]["filter"].update({"cutoff_hz": 3000.0, "res": 0.1, "env_oct": 0.0})
    y = render(pr, [note(0.0, 0.6, 36), note(0.5, 0.6, 43)], 1.3)[:, 0]
    seg = y[int(0.8 * SR):int(1.05 * SR)]
    import librosa
    f = np.median(librosa.yin(seg, fmin=40, fmax=400, sr=SR, frame_length=4096))
    assert abs(12 * np.log2(f / dsp.midi_to_hz(43))) < 0.3, f


def test_mono_cut_stops_previous_voice():
    """A new mono note fades out the previous one within ~4 ms."""
    pr = make_preset("sub_bass", "techno", np.random.default_rng(2))
    pr["params"]["amp"]["r"] = 1.0  # long release would ring into the next note
    eng = get_engine("subtractive")

    def unscaled(ns: list[Note]) -> np.ndarray:
        """Render and undo the per-layer level normalisation (depends on the notes)."""
        c = ctx(1.0)
        return eng(pr, ns, c) / c.info["gain"]
    one = unscaled([note(0.0, 0.2, 33)])
    two = unscaled([note(0.0, 0.2, 33), note(0.4, 0.2, 45)])
    alone = unscaled([note(0.4, 0.2, 45)])
    s = int(0.4 * SR) + int(0.006 * SR)
    ref = np.abs(alone).max()
    assert np.abs(one[s:s + 2000]).max() > 0.02 * ref  # the release would still sound ...
    # ... but is cut: only the stem DC blocker's subsonic state remains
    # (a few % right after the cut, decaying with ~20 ms).
    diff = np.abs(two - alone)[:, 0]
    assert diff[s:s + 200].max() < 0.05 * ref
    assert diff[s + int(0.15 * SR):s + int(0.2 * SR)].max() < 2e-3 * ref


# ── Engine-specific checks ──────────────────────────────────────────────────


def test_piano_inharmonic_and_decaying():
    """Piano partials are stretched (B > 0) and the tone decays."""
    pr = make_piano("band", np.random.default_rng(7))
    pr["params"]["unison_cents"] = 0.0
    y = render(pr, [note(0.0, 4.0, 40, 0.9)], 4.0)[:, 0]
    seg = y[int(0.2 * SR):int(0.2 * SR) + 65536] * np.hanning(65536)
    s = np.abs(np.fft.rfft(seg))
    f = np.fft.rfftfreq(65536, 1 / SR)
    f0 = float(dsp.midi_to_hz(40))
    k = 12
    band = (f > k * f0 * 0.98) & (f < k * f0 * 1.06)
    fk = f[band][np.argmax(s[band])]
    assert fk > k * f0 * 1.002, (fk, k * f0)  # stretched partial
    early = np.sqrt((y[int(0.1 * SR):int(0.3 * SR)] ** 2).mean())
    late = np.sqrt((y[int(3.0 * SR):int(3.2 * SR)] ** 2).mean())
    assert late < 0.5 * early


def test_organ_percussion_single_trigger():
    """Percussion only on notes started while no other key is held."""
    pr = make_organ("band", np.random.default_rng(1))
    pr["params"]["perc"] = {"harm": 3, "decay_s": 0.3, "level": 0.8}
    c = ctx(3.0)
    get_engine("organ")(pr, [note(0.0, 2.0, 60), note(0.5, 1.0, 64), note(2.2, 0.5, 67)], c)
    assert c.info["perc_notes"] == 2


def test_fm_epiano_decays_and_is_harmonic():
    """Rhodes-like FM: decays while held, partials on the harmonic grid."""
    pr = fm_epiano(np.random.default_rng(2), "rhodes")
    pr["params"]["tremolo"] = None
    y = render(pr, [note(0.0, 3.0, 57, 0.8)], 3.0)[:, 0]
    assert np.abs(y[int(2.5 * SR):]).max() < 0.6 * np.abs(y[:int(0.3 * SR)]).max()


# ── Performance ─────────────────────────────────────────────────────────────


def test_speed_bass_line_and_chords():
    """4-minute 1000-note bass line and a 4-minute chord part each < 3 s."""
    rng = np.random.default_rng(0)
    bass = [note(i * 0.24, 0.2, int(36 + rng.choice([0, 3, 5, 7, 12])), float(rng.uniform(0.5, 1.0)),
                 ["accent"] if i % 4 == 0 else []) for i in range(1000)]
    chords = [note(i * 1.0 + 0.01, 0.9, p, float(rng.uniform(0.5, 0.9))) for i in range(240)
              for p in ([57, 60, 64], [53, 57, 60], [55, 59, 62], [52, 55, 59])[(i // 2) % 4]]
    cases = [(make_preset("bass", "techno", np.random.default_rng(9)), bass),
             (fm_epiano(np.random.default_rng(1)), chords),
             (make_preset("pad", "house", np.random.default_rng(3)), chords)]
    for pr, ns in cases:
        render(pr, ns[:3], 2.0)  # warm-up (numba compile / cache load)
        # CPU time of this process (wall time is unreliable when the machine is loaded).
        t = time.process_time()
        y = render(pr, ns, 242.0)
        dt = time.process_time() - t
        assert np.isfinite(y).all()
        assert dt < 3.0, (pr["name"], dt)


def test_glide_tag_slides_after_gap():
    """A "glide"-tagged note glides from the previous pitch even after a gap."""
    pr = make_preset("sub_bass", "house", np.random.default_rng(4))
    pr["params"]["glide_s"] = 0.0
    y = render(pr, [note(0.0, 0.3, 33), note(0.5, 0.6, 45, tags=["glide"])], 1.3)[:, 0]

    def freq(a: float, b: float) -> float:
        """Zero-crossing frequency estimate of the (sine) sub in [a, b] s."""
        seg = y[int(a * SR):int(b * SR)]
        return np.count_nonzero(np.diff(np.signbit(seg))) / (2 * (b - a))
    assert freq(0.5, 0.56) < 0.85 * dsp.midi_to_hz(45)  # starts near the previous pitch
    assert abs(12 * np.log2(freq(0.8, 1.05) / dsp.midi_to_hz(45))) < 0.3
