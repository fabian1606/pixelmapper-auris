"""Tests of the mix / master additions: tonal balance (tonal.py), loudness
gain staging (levels.py), sanity checks (checks.py), sample selection
(sampler_select.py, sampler_pitched.py).

Run: $PY -m pytest src/training/gen/render/test_mix.py -q
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from gen.render import checks, levels, tonal  # noqa: E402
from gen.render.drum_test_fakes import FakeLibrary, _info  # noqa: E402
from gen.render.engines import sampler_pitched, sampler_select  # noqa: E402
from gen.render.master import master_chain  # noqa: E402
from gen.render.mixer import render_score  # noqa: E402
from gen.render.testing import make_test_score  # noqa: E402
from gen.score import Note  # noqa: E402
from gen.sounds.library import InstrumentInfo, Zone  # noqa: E402

SR = 44100


def pink(n: int, seed: int = 0, tilt_db_oct: float = -3.0) -> np.ndarray:
    """Stereo noise with a spectral tilt (dB/octave), peak 0.5."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.0)
    x = np.fft.irfft(spec * (f / 1000.0) ** (tilt_db_oct / 6.02), n)
    x -= x.mean()
    x *= 0.5 / np.abs(x).max()
    return np.stack([x, x], axis=1)


# ── tonal.py ─────────────────────────────────────────────────────────────────


def test_mel_filterbank_matches_librosa():
    """Own Slaney filterbank == librosa.filters.mel defaults."""
    import librosa

    ref = librosa.filters.mel(sr=22050, n_fft=2048, n_mels=80, fmin=0.0, fmax=11025.0)
    assert np.allclose(tonal.mel_filterbank(), ref, atol=1e-6)


def test_shape_matches_reference_measure():
    """tonal.mel_shape agrees with train/features.py `_profile` within 0.7 dB per control band."""
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "train")))
    import features

    x = pink(SR * 20, seed=3)
    ref = features._profile([features.audio_to_logmel(x.mean(axis=1) * 30.0, SR)])["shape"]
    own = tonal.mel_shape(x, SR)
    assert np.abs(tonal.control(own) - tonal.control(ref)).max() < 0.7


def test_match_curve_is_partial_and_clamped():
    """Correction = -strength * deviation, limited to +-max_db, zero for the target itself."""
    assert np.abs(tonal.match_curve(tonal.TARGET_SHAPE, 0.8, 5.0)).max() < 1e-9
    dev = tonal.TARGET_SHAPE.copy()
    dev[:10] += 20.0  # far too much low end
    c = tonal.match_curve(dev, 0.7, 5.0)
    assert c[:3].min() >= -5.0 - 1e-9 and c[0] < -4.0 and c[-1] > 0.0
    assert np.abs(c).max() <= 5.0 + 1e-9


def test_apply_curve_moves_shape_and_keeps_timing():
    """The FIR EQ changes the measured shape by about the curve and does not shift an impulse."""
    x = pink(SR * 12, seed=1)
    curve = np.array([-4.0, -4.0, -3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0])
    y = tonal.apply_curve(x, SR, curve)
    d = tonal.control(tonal.mel_shape(y, SR)) - tonal.control(tonal.mel_shape(x, SR))
    want = curve - curve.mean()
    assert np.abs((d - d.mean()) - want)[1:].max() < 1.0  # the sub band is the least exact
    imp = np.zeros((SR, 2))
    imp[5000] = 1.0
    out = tonal.apply_curve(imp, SR, curve)
    assert int(np.argmax(np.abs(out[:, 0]))) == 5000


def test_master_pulls_dull_mix_towards_target_and_stays_legal():
    """A bass-heavy pre-master ends closer to the target shape; peak below 0 dBFS, no DC."""
    pre = pink(SR * 12, seed=2, tilt_db_oct=-7.0).astype(np.float32)
    rng = np.random.default_rng(5)
    mix, info = master_chain(pre, SR, "pop", rng, {"tonal": {"strength": 0.8, "max_db": 5.0, "offset": None}})
    off, _ = master_chain(pre, SR, "pop", np.random.default_rng(5), {"tonal": None})
    tgt = tonal.control(tonal.TARGET_SHAPE)

    def err(z):
        d = tonal.control(tonal.mel_shape(z.astype(np.float64), SR)) - tgt
        return float(np.abs(d - d.mean()).mean())

    assert err(mix) < err(off) - 0.5
    assert np.abs(mix).max() < 1.0 and abs(float(mix.mean())) < 1e-3
    assert len(info["tonal"]["curve_db"]) == len(tonal.CONTROL_BANDS)


# ── levels.py ────────────────────────────────────────────────────────────────


def test_loudness_staging_equalises_quiet_and_loud_sources():
    """Two pitched layers that differ 12 dB at the engine end at the same mix loudness; drums use the peak table."""
    t = np.arange(SR * 4) / SR
    tone = 0.5 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    x = np.stack([tone, tone], axis=1)
    g1, i1 = levels.layer_level_db("pad", "pop", x, SR)
    g2, i2 = levels.layer_level_db("pad", "pop", x * 0.25, SR)
    assert i1["level_mode"] == "loudness" and abs((g2 - g1) - 12.04) < 0.1
    assert abs(levels.loud_part_lufs(x * 10 ** (g1 / 20), SR) - levels.ROLE_TARGET_LUFS["pad"]) < 0.1
    gk, ik = levels.layer_level_db("kick", "pop", x, SR)
    assert ik["level_mode"] == "peak" and gk == levels.ROLE_LEVEL_DB["kick"] + levels.STYLE_LEVEL_DB["pop"]["kick"]
    assert levels.layer_level_db("pad", "pop", np.zeros((SR, 2)), SR)[1]["level_mode"] == "silent"


def test_no_layer_dominates_or_vanishes():
    """In a full mix no pitched stem is more than 20 dB away from the vocal level."""
    score = make_test_score(seed=3, style="band", roles=["kick", "snare", "bass", "pad", "lead", "vocal", "guitar_strum",
                                                           "piano"], bars=4, bpm=120.0)
    res = render_score(score, library=False)
    lufs = {lay.role: levels.loud_part_lufs(res.stems[lay.id].astype(np.float64), SR) for lay in score.layers}
    for role in ("bass", "pad", "lead", "guitar_strum", "piano"):
        assert abs(lufs[role] - lufs["vocal"]) < 20.0, (role, lufs)
    assert checks.check_render(res)["stem_sum_err_db"] < -100.0


# ── checks.py ────────────────────────────────────────────────────────────────


def _result(mix, stems, lufs=-9.0):
    """Minimal RenderResult stand-in."""
    pre = np.sum(list(stems.values()), axis=0).astype(np.float32)
    return SimpleNamespace(sr=SR, mix=mix.astype(np.float32), premaster=pre, stems=stems, master_info={"lufs": lufs})


def test_checks_flag_gross_faults():
    """Clean render passes; DC, clipping, silent layer and broken stem sum are reported."""
    a = (pink(SR * 3, 1) * 0.5).astype(np.float32)
    b = (pink(SR * 3, 2) * 0.5).astype(np.float32)
    ok = checks.check_render(_result(a + b, {"x.a": a, "x.b": b}))
    assert ok["ok"], ok["problems"]
    assert any("DC" in p for p in checks.check_render(_result(a + b + 0.01, {"x.a": a, "x.b": b}))["problems"])
    assert any("peak" in p for p in checks.check_render(_result((a + b) * 8, {"x.a": a, "x.b": b}))["problems"])
    silent = checks.check_render(_result(a, {"x.a": a, "x.b": b * 0}))
    assert silent["silent_layers"] == ["x.b"]
    bad = _result(a + b, {"x.a": a, "x.b": b})
    bad.premaster = a
    assert any("sum" in p for p in checks.check_render(bad)["problems"])
    assert any("loudness" in p for p in checks.check_render(_result(a + b, {"x.a": a, "x.b": b}, lufs=-30.0))["problems"])


# ── sample selection ─────────────────────────────────────────────────────────


class _PitchedLib:
    """Fake library with three 'strings' instruments: low 16 kHz, low full-band, high full-band."""

    def __init__(self):
        self.insts = []
        self.infos = {}
        for name, roots, tags in (("nsynth/low16k", range(24, 55, 3), ("sr16k",)),
                                  ("real/cello", range(36, 78, 3), ()), ("real/violin", range(55, 87, 3), ()),
                                  ("real/cello-pizz", range(36, 78, 3), ())):
            zones = []
            for r in roots:
                sid = f"{name}/{r}"
                self.infos[sid] = _info(sid, "pitched", None, "acoustic", family="strings", instrument=name,
                                        pitch_midi=r, velocity_layer=0, n_velocity_layers=1, tags=tags)
                zones.append(Zone(r, 0, sid))
            self.insts.append(InstrumentInfo(id=name, family="strings", source_pack="fake", style="acoustic",
                                             licence="CC0", attribution="", n_velocity_layers=1, zones=zones))

    def instruments(self, family=None):
        return [i for i in self.insts if family is None or i.family == family]

    def info(self, sid):
        return self.infos[sid]


def test_pitched_choice_fits_range_and_prefers_fullband():
    """High notes never pick a bass-range instrument; `exclude` drops ids; 16 kHz sources are picked less."""
    lib = _PitchedLib()
    hi = [Note(t=0.0, dur=1.0, pitch=p, vel=0.8, grid_t=0.0) for p in (72, 76, 79)]
    lo = [Note(t=0.0, dur=1.0, pitch=p, vel=0.8, grid_t=0.0) for p in (36, 40, 43)]
    q = {"mode": "pitched", "family": "strings", "exclude": ["pizz"]}
    picks = np.linspace(0.0, 0.999, 200)
    hi_ids = {sampler_pitched.choose_instrument({"query": q, "pick": float(u)}, lib, hi).id for u in picks}
    assert hi_ids == {"real/cello", "real/violin"}
    lo_ids = [sampler_pitched.choose_instrument({"query": q, "pick": float(u)}, lib, lo).id for u in picks]
    assert set(lo_ids) == {"real/cello", "nsynth/low16k"}
    assert lo_ids.count("nsynth/low16k") < 0.35 * len(lo_ids)


def test_loop_extend_sustains_without_jumps():
    """Sustained samples are extended smoothly; decaying ones are left alone."""
    t = np.arange(SR) / SR
    x = np.stack([np.sin(2 * np.pi * 220 * t)] * 2, axis=1) * 0.5
    y = sampler_pitched.loop_extend(x, 3 * SR, SR)
    assert y.shape[0] == 3 * SR
    assert np.sqrt(np.mean(y[2 * SR:] ** 2)) > 0.25  # still sounding
    assert np.abs(np.diff(y[:, 0])).max() < 0.06  # no click (a 220 Hz sine at 0.5 moves < 0.016 per sample)
    dec = x * np.exp(-t / 0.08)[:, None]
    assert sampler_pitched.loop_extend(dec, 3 * SR, SR).shape[0] == SR


def test_kit_choice_shared_across_roles_and_any_style_last_resort():
    """All roles of a track use one kit; a missing preferred style falls back to any style."""
    lib = FakeLibrary()
    for seed in range(8):
        kits = {sampler_select.candidates(lib, role, ["electronic-909"], False, True, seed, 0.3)[1]
                for role in ("kick", "snare")}
        assert len(kits) == 1 and None not in kits
    chosen = {sampler_select.candidates(lib, "kick", ["electronic-909"], False, True, seed, 0.3)[1] for seed in range(40)}
    assert len(chosen) == 3  # every kit is reachable
    cands, kit = sampler_select.candidates(lib, "kick", ["acoustic"], False, True, 1, 0.3)
    assert cands and kit is not None  # no acoustic kit in the fake library -> any style


# ── Hit-level staging, kick click layer, automation (2026-12-20) ─────────────


def _hit_db(stem: np.ndarray, layer) -> float:
    """Hit level of a rendered drum stem (the measure the staging uses)."""
    return levels.hit_level_db(stem, sorted(layer.notes, key=lambda nt: nt.t), SR)


@pytest.mark.parametrize("role,style", [("kick", "techno"), ("kick", "band"), ("snare", "pop"), ("clap", "house")])
def test_hit_staging_reaches_target(role, style):
    """Kick / snare / clap stems sit at their hit target whatever the velocity, preset or layer gain."""
    from gen.render.mixer import render_layer

    got = []
    for seed, vel, gain in ((1, 0.45, 0.0), (2, 0.7, 0.0), (3, 1.0, 2.5)):
        score = make_test_score(seed=seed, style=style, roles=[role], bars=4, humanise_ms=0.0)
        lay = score.layers[0]
        lay.gain_db = gain
        for nt in lay.notes:
            nt.vel = vel
        stem, info = render_layer(score, lay, None)
        trim = float(lay.instrument["preset"].get("fx", {}).get("level_db", 0.0)) + gain
        got.append(_hit_db(stem, lay) - trim)
        assert info["level_mode"] == "hit"
    target = levels.HIT_TARGET_DB[role][style]
    assert max(abs(g - target) for g in got) < 0.6, (got, target)


def test_hit_staging_ignores_faded_hits():
    """A fade-out by `gain_db` automation must not raise the whole kick layer."""
    from gen.render.mixer import render_layer

    score = make_test_score(seed=4, style="hiphop", roles=["kick"], bars=8, humanise_ms=0.0)
    lay = score.layers[0]
    plain, _ = render_layer(score, lay, None)
    end = score.duration_s
    lay.automation = {"gain_db": [(0.0, 0.0), (0.75 * end, 0.0), (end, -40.0)]}
    faded, _ = render_layer(score, lay, None)
    n = int(0.7 * end * SR)
    a, b = np.sqrt((plain[:n] ** 2).mean()), np.sqrt((faded[:n] ** 2).mean())
    assert abs(20 * np.log10(b / a)) < 0.5
    assert np.abs(faded[-int(0.1 * end * SR):]).max() < 0.2 * np.abs(faded[:n]).max()


def _sub_kick_layer(n_hits: int = 16, click: float = 0.0) -> tuple[np.ndarray, list]:
    """Dry layer of pure 55 Hz thumps (optionally with a 3 kHz tick) every 0.5 s."""
    t = np.arange(int(0.3 * SR)) / SR
    hit = np.sin(2 * np.pi * 55.0 * t) * np.exp(-t / 0.08) * np.minimum(t / 0.004, 1.0)
    hit = hit + click * np.sin(2 * np.pi * 3000.0 * t) * np.exp(-t / 0.003)
    x = np.zeros((int((n_hits * 0.5 + 1.0) * SR), 2))
    notes = []
    for k in range(n_hits):
        i = int(round((0.25 + 0.5 * k) * SR))
        g = 0.5 if k % 2 else 1.0
        x[i:i + len(hit)] += (g * hit)[:, None]
        notes.append(Note(t=i / SR, dur=0.2, pitch=36, vel=g, grid_t=i / SR))
    return x, notes


def test_kick_top_added_only_to_dull_kicks():
    """A sub-only kick gets a click that lifts its attack to the drawn floor, scaled per hit and
    starting exactly at the note; a kick that already has a click stays untouched."""
    from gen.render import kick_top

    dry, notes = _sub_kick_layer()
    onsets = np.array([int(round(nt.t * SR)) for nt in notes])
    before = kick_top.top_ratio_db(dry, onsets, SR)
    out, info = kick_top.add_kick_top(dry, notes, SR, np.random.default_rng(1), "techno")
    after = kick_top.top_ratio_db(out, onsets, SR)
    lo, hi = kick_top.TOP_FLOOR_DB["techno"]
    assert before < -25.0 and lo - 2.5 <= after <= hi + 2.5 and "kick_top_db" in info
    added = out - dry
    for i in onsets:
        assert np.abs(added[i - 200:i]).max() == 0.0  # nothing before the note
        assert np.abs(added[i:i + 64]).max() > 0.0  # energy right at the note
    loud = np.abs(added[onsets[0]:onsets[0] + 400]).max()
    soft = np.abs(added[onsets[1]:onsets[1] + 400]).max()
    assert 0.3 < soft / loud < 0.8  # follows the hit level (0.5)
    bright, notes2 = _sub_kick_layer(click=0.7)
    same, info2 = kick_top.add_kick_top(bright, notes2, SR, np.random.default_rng(1), "techno")
    assert same is bright and "kick_top_db" not in info2


def test_gain_automation_fade_in_is_applied():
    """`gain_db` automation (fade-in from -18 dB before a section) changes the stem level by that amount."""
    from gen.render.mixer import render_layer

    for role in ("chords", "hat_closed", "kick"):
        score = make_test_score(seed=5, style="house", roles=[role], bars=8, humanise_ms=0.0)
        lay = score.layers[0]
        for nt in lay.notes:
            nt.vel = 0.8
        half = 0.5 * 8 * 4 * 60.0 / score.tempo_bpm
        ref, _ = render_layer(score, lay, None)
        lay.automation = {"gain_db": [(0.0, -18.0), (half, -18.0), (half + 0.001, 0.0)]}
        stem, _ = render_layer(score, lay, None)
        a, b = int(0.1 * half * SR), int(0.9 * half * SR)
        early = 20 * np.log10(np.sqrt((stem[a:b] ** 2).mean()) / np.sqrt((ref[a:b] ** 2).mean()))
        c, d = int(1.1 * half * SR), int(1.9 * half * SR)
        late = 20 * np.log10(np.sqrt((stem[c:d] ** 2).mean()) / np.sqrt((ref[c:d] ** 2).mean()))
        assert abs(early + 18.0) < 1.0 and abs(late) < 0.7, (role, early, late)


def test_cutoff_and_hpf_rides_are_applied():
    """`cutoff` automation darkens a bass / chord layer while it is low, `hpf` removes its lows."""
    from gen.render.mixer import render_layer

    def band(x, lo, hi):
        """Power of the mono signal between lo and hi Hz."""
        spec = np.abs(np.fft.rfft(x.mean(axis=1))) ** 2
        f = np.fft.rfftfreq(x.shape[0], 1 / SR)
        return float(spec[(f >= lo) & (f < hi)].sum()) + 1e-20

    for role in ("bass", "chords"):
        score = make_test_score(seed=6, style="techno", roles=[role], bars=8, humanise_ms=0.0)
        lay = score.layers[0]
        half = 0.5 * 8 * 4 * 60.0 / score.tempo_bpm
        n1 = int(half * SR)
        ref, _ = render_layer(score, lay, None)
        lay.automation = {"cutoff": [(0.0, 0.25), (half, 0.25), (half + 0.001, 1.0)]}
        ride, _ = render_layer(score, lay, None)
        hi_drop = 10 * np.log10(band(ride[:n1], 1500, 12000) / band(ref[:n1], 1500, 12000))
        assert hi_drop < -6.0, (role, hi_drop)  # cutoff 0.25 = 376 Hz
        assert abs(10 * np.log10(band(ride[n1 + SR:], 1500, 12000) / band(ref[n1 + SR:], 1500, 12000))) < 1.5
        lay.automation = {"hpf": [(0.0, 0.7), (half, 0.7), (half + 0.001, 0.0)]}
        thin, _ = render_layer(score, lay, None)
        lo_drop = 10 * np.log10(band(thin[:n1], 30, 250) / band(ref[:n1], 30, 250))
        assert lo_drop < -6.0, (role, lo_drop)  # hpf 0.7 = 502 Hz


def test_bass_ring_out():
    """Hip-hop / pop / band basses ring after the written note end; techno basses and other roles do not change."""
    from gen.render.mixer import render_layer

    rng = np.random.default_rng(0)
    pre = {"engine": "subtractive", "params": {"amp": {"a": 0.002, "d": 0.3, "s": 0.8, "r": 0.03}},
           "fallback": {"engine": "x", "params": {"release_s": 0.1}}}
    out = levels.ring_out(pre, "bass", "hiphop", rng)
    lo, hi = levels.BASS_RING_S["hiphop"]
    assert lo <= out["params"]["amp"]["r"] <= hi and lo <= out["fallback"]["params"]["release_s"] <= hi
    assert pre["params"]["amp"]["r"] == 0.03  # the stored preset is not modified
    assert levels.ring_out(pre, "bass", "techno", rng) is pre and levels.ring_out(pre, "lead", "hiphop", rng) is pre
    # In audio: the gap after a short bass note still carries sound in hip-hop, not in techno.
    tails = {}
    for style in ("hiphop", "techno"):
        score = make_test_score(seed=7, style=style, roles=["bass"], bars=2, humanise_ms=0.0)
        lay = score.layers[0]
        lay.instrument["preset"] = {"engine": "subtractive", "name": "test bass", "role": "bass", "fx": {}, "params": {
            "mono": True, "oscs": [{"shape": "saw", "level": 1.0}], "amp": {"a": 0.002, "d": 0.3, "s": 0.9, "r": 0.03},
            "filter": {"mode": "lp", "cutoff_hz": 800.0, "res": 0.1, "stages": 2, "env_oct": 0.0, "keytrack": 0.3, "vel_oct": 0.0},
            "fenv": {"a": 0.001, "d": 0.2, "s": 0.5, "r": 0.1}, "vel": {"sens": 0.5, "curve": 1.5}}}
        lay.notes = [Note(t=0.5, dur=0.2, pitch=36, vel=0.8, grid_t=0.5)]
        stem, _ = render_layer(score, lay, None)
        body = np.sqrt((stem[int(0.55 * SR):int(0.65 * SR)] ** 2).mean())
        tails[style] = np.sqrt((stem[int(0.9 * SR):int(1.0 * SR)] ** 2).mean()) / body
    assert tails["hiphop"] > 0.05 and tails["techno"] < 0.01, tails
