"""Presets for guitar, vocal and fx roles: `make_misc_preset(role, style, rng)`.

Returns {"engine", "name", "params", optionally a partial "fx"} (the rest of
the fx block is randomised by `presets_fx.default_fx`; partial keys win).

Guitar (engine "guitar", roles guitar_strum / guitar_riff), ranges:
    t60 2.5-7 s (fundamental decay at 82 Hz; scales by (82/f0)**t60_exp,
    t60_exp 0.4-0.7), t60_hi 0.08-0.9 s (decay near 4 kHz: dark..bright),
    hardness 0.25-0.9, pick_pos 0.08-0.22, pickup_pos 0 (acoustic) /
    0.06-0.12 (bridge) / 0.18-0.3 (neck), release_s 0.04-0.15,
    detune_cents 0.5-2.5, vel_gamma 1.2-2.0, mute_amount 0 (house 0.3-0.7),
    mute_t60 0.08-0.25, body_size 0.85-1.2, body_mix 0.55-0.85,
    pre_gain_db clean 0-8 / crunch 14-24 / distorted 26-38, mid_hump_db 2-7,
    bass_db -3..4, mid_db -6..3, treble_db -4..4, cab_lp_hz 4000-7000,
    cab_spread 0.02-0.07.
    Styles: band = crunch/distorted rhythm, clean or driven riffs/arpeggios,
    some acoustic strums; pop = acoustic (body model) or clean chorused
    electric; hiphop = clean jazzy neck pickup, dark; house = clean bright
    funky, partially muted; dnb/techno = rare, clean (delay) or crunch.
Vocal (engine "vocal"), ranges:
    voice 0-0.3 (male) / 0.7-1 (female), formant_scale 0.94-1.06 (chops
    0.85-1.35), oq 0.45-0.7, tilt 0.05-0.45, breath 0.03-0.2,
    vib_rate 4.8-6.5 Hz, vib_depth_cents 15-55 (chops 0), vib_delay_s
    0.15-0.45, glide_s 0.04-0.12, scoop_cents 0-50, jitter_cents 2-7,
    attack_s 0.015-0.06 (chops 0.002-0.006), release_s 0.06-0.2 (chops
    0.015-0.06), vel_gamma 1.1-1.6, consonant_prob 0-0.8, legato_gap_s
    0.05-0.12, coart_s 0.05-0.1, diphthong_prob 0.1-0.4, consonant_level 0.15-0.35 (burst peak
    relative to the note level). Leads: pop/hiphop breath 0.08-0.2, band oq
    0.45-0.55 + vibrato 30-55 cents, electronic vibrato 10-30 / scoop 0-20.
    Kinds: lead (lyric vowels + consonants), ooh/aah/hum (one vowel per
    phrase), chop (one short stab per note; house/dnb/techno mostly).
FX (engine "fx"): riser (start_db -36..-18, f_lo 150-600 -> f_hi 5-14 kHz,
    pitch rise 12-36 st, 1-7 saws), downlifter (end_db -45..-25, f_hi 6-14 kHz
    -> f_lo 150-500, pitch fall 12-36 st), impact (boom 90-180 -> 30-50 Hz,
    boom decay 0.6-2.5 s, tail 1.5-4.5 s), sweep (BP/LP/HP 200-800 Hz <->
    4-14 kHz, up 60 %, depth -24..-10 dB).
"""

from __future__ import annotations

import numpy as np

from gen.render.presets_fx import _u


def _pick(rng: np.random.Generator, options: dict) -> str:
    """Weighted choice from {option: weight}."""
    keys = list(options)
    w = np.asarray([options[k] for k in keys], float)
    return str(keys[int(rng.choice(len(keys), p=w / w.sum()))])


# ── Guitar ───────────────────────────────────────────────────────────────────

_GUITAR_TYPES = {  # (role kind, style) -> {type: weight}
    ("strum", "band"): {"crunch": 0.45, "distorted": 0.3, "acoustic": 0.15, "clean": 0.1},
    ("riff", "band"): {"clean": 0.4, "crunch": 0.3, "distorted": 0.3},
    ("strum", "pop"): {"acoustic": 0.75, "clean": 0.25},
    ("riff", "pop"): {"acoustic": 0.45, "clean": 0.55},
    ("strum", "hiphop"): {"jazz": 0.8, "acoustic": 0.2},
    ("riff", "hiphop"): {"jazz": 1.0},
    ("strum", "house"): {"funk": 0.85, "clean": 0.15},
    ("riff", "house"): {"funk": 0.6, "clean": 0.4},
}


def _guitar(role: str, style: str, rng: np.random.Generator) -> dict:
    """Guitar preset: acoustic / clean / jazz / funk / crunch / distorted."""
    kind = "strum" if role == "guitar_strum" else "riff"
    typ = _pick(rng, _GUITAR_TYPES.get((kind, style), {"clean": 0.6, "crunch": 0.4}))
    p = {"t60": _u(rng, 3.0, 7.0), "t60_exp": _u(rng, 0.4, 0.7), "t60_hi": _u(rng, 0.2, 0.5),
         "hardness": _u(rng, 0.4, 0.8), "pick_pos": _u(rng, 0.08, 0.22), "pickup_pos": _u(rng, 0.06, 0.12),
         "release_s": _u(rng, 0.04, 0.15), "detune_cents": _u(rng, 0.5, 2.5), "vel_gamma": _u(rng, 1.2, 2.0),
         "mute_amount": 0.0, "mute_t60": _u(rng, 0.08, 0.25), "max_ring_s": _u(rng, 4.0, 8.0),
         "body": "electric", "amp": "clean", "pre_gain_db": _u(rng, 0, 8), "mid_hump_db": _u(rng, 2, 7),
         "bass_db": _u(rng, -3, 4), "mid_db": _u(rng, -2, 3), "treble_db": _u(rng, -3, 4),
         "cab_lp_hz": _u(rng, 5000, 7000), "cab_spread": _u(rng, 0.02, 0.07)}
    fx: dict = {}
    if typ == "acoustic":
        p.update(body="acoustic", amp="none", pickup_pos=0.0, t60=_u(rng, 2.5, 5.0), t60_hi=_u(rng, 0.3, 0.9),
                 body_size=_u(rng, 0.85, 1.2), body_mix=_u(rng, 0.55, 0.85))
        name = "acoustic strum guitar" if kind == "strum" else "acoustic picked guitar"
    elif typ == "jazz":
        p.update(pickup_pos=_u(rng, 0.18, 0.3), t60_hi=_u(rng, 0.08, 0.2), hardness=_u(rng, 0.25, 0.5),
                 treble_db=_u(rng, -4, 0), bass_db=_u(rng, 0, 4), cab_lp_hz=_u(rng, 4000, 5500))
        name = "clean jazzy guitar"
        if rng.random() < 0.5:
            fx["chorus"] = {"mix": _u(rng, 0.15, 0.35), "rate_hz": _u(rng, 0.2, 0.8),
                            "depth_ms": _u(rng, 1.0, 3.0), "base_ms": _u(rng, 8, 15)}
    elif typ == "funk":
        p.update(mute_amount=_u(rng, 0.3, 0.7), t60_hi=_u(rng, 0.3, 0.7), hardness=_u(rng, 0.6, 0.9),
                 release_s=_u(rng, 0.03, 0.07), treble_db=_u(rng, 1, 4))
        name = "clean funky muted guitar"
    elif typ in ("crunch", "distorted"):
        hi = typ == "distorted"
        p.update(amp=typ, pre_gain_db=_u(rng, 26, 38) if hi else _u(rng, 14, 24),
                 mid_db=_u(rng, -6, 2) if hi else _u(rng, -2, 3), cab_lp_hz=_u(rng, 4000, 5500),
                 pickup_pos=_u(rng, 0.06, 0.12), hardness=_u(rng, 0.5, 0.9))
        name = f"{typ} {'rhythm' if kind == 'strum' else 'lead'} guitar"
        fx["drive"] = {"amount": 0.0, "kind": "tanh"}  # the amp already drives
    else:
        name = "clean electric guitar"
        if style in ("pop", "dnb", "techno") and rng.random() < 0.6:
            fx["chorus"] = {"mix": _u(rng, 0.2, 0.45), "rate_hz": _u(rng, 0.3, 1.2),
                            "depth_ms": _u(rng, 1.5, 4.0), "base_ms": _u(rng, 8, 18)}
    if style in ("dnb", "techno") and rng.random() < 0.6:
        fx["delay"] = {"beats": float(rng.choice([0.75, 0.5, 0.375])), "feedback": _u(rng, 0.25, 0.45),
                       "mix_db": _u(rng, -18, -12), "lp_hz": _u(rng, 2000, 5000), "hp_hz": _u(rng, 200, 500),
                       "pingpong": True}
    preset = {"engine": "guitar", "name": name, "params": p, "fx": fx}
    return _maybe_sampled_guitar(preset, typ, rng)


# Real guitar multisamples (gen.sounds.library family "guitar") per guitar
# type: (probability, library styles). DI electric samples get a cabinet-like
# EQ (and drive for crunch/distorted) from the layer fx; muted funk guitars
# stay synthetic (the sampler has no palm-mute articulation).
GUITAR_SAMPLE = {"acoustic": (0.9, ["acoustic"]), "clean": (0.88, ["electric-di"]),
                 "jazz": (0.88, ["electric-di"]), "crunch": (0.65, ["electric-di"]),
                 "distorted": (0.55, ["electric-di"])}


def _maybe_sampled_guitar(preset: dict, typ: str, rng: np.random.Generator) -> dict:
    """Wrap a guitar preset as a sampler preset (synth fallback) with p per type."""
    prob, styles = GUITAR_SAMPLE.get(typ, (0.0, None))
    if rng.random() >= prob:
        return preset
    try:
        from gen.render.presets_sampler import sampler_preset
    except ImportError:
        return preset
    fx = dict(preset.get("fx", {}))
    if styles == ["electric-di"]:
        # Cabinet-ish voicing of the DI signal: low-pass + mid hump (+ amp drive).
        fx["lpf_hz"] = _u(rng, 4500, 7500)
        fx["eq"] = [{"type": "peak", "f": _u(rng, 700, 1800), "g_db": _u(rng, 1, 5), "q": _u(rng, 0.6, 1.2)}]
        if typ in ("crunch", "distorted"):
            # Amp drive on the (full-band) DI signal, then the cabinet low-pass.
            fx["drive"] = {"amount": _u(rng, 0.35, 0.55) if typ == "crunch" else _u(rng, 0.6, 0.85), "kind": "asym"}
            fx["lpf_hz"] = 0.0
            fx["post_lpf_hz"] = _u(rng, 4200, 6000)
    out = sampler_preset({"mode": "pitched", "family": "guitar", "styles": styles, "any_style": False},
                         fallback=preset, rng=rng, name=f"sampled {preset['name']}",
                         release_s=_u(rng, 0.05, 0.2))
    out["fx"] = fx
    return out


# ── Vocal ────────────────────────────────────────────────────────────────────

_VOCAL_KINDS = {
    "house": {"chop": 0.55, "lead": 0.3, "ooh": 0.15}, "dnb": {"chop": 0.55, "lead": 0.25, "ooh": 0.2},
    "techno": {"chop": 0.6, "ooh": 0.3, "lead": 0.1}, "hiphop": {"lead": 0.6, "chop": 0.3, "ooh": 0.1},
    "pop": {"lead": 0.8, "ooh": 0.2}, "band": {"lead": 0.85, "ooh": 0.15},
}


def _vocal(style: str, rng: np.random.Generator) -> dict:
    """Vocal preset: lyric lead, ooh/aah/hum backing or pitched chops."""
    kind = _pick(rng, _VOCAL_KINDS.get(style, {"lead": 1.0}))
    female = rng.random() < 0.6
    # Softer source than before (more spectral tilt and breath): less buzz.
    p = {"voice": _u(rng, 0.7, 1.0) if female else _u(rng, 0.0, 0.3), "formant_scale": _u(rng, 0.94, 1.06),
         "oq": _u(rng, 0.5, 0.72), "tilt": _u(rng, 0.25, 0.6), "breath": _u(rng, 0.08, 0.25),
         "vib_rate": _u(rng, 4.8, 6.5), "vib_depth_cents": _u(rng, 15, 55), "vib_delay_s": _u(rng, 0.15, 0.45),
         "glide_s": _u(rng, 0.04, 0.12), "scoop_cents": _u(rng, 0, 50), "jitter_cents": _u(rng, 2, 7),
         "attack_s": _u(rng, 0.015, 0.06), "release_s": _u(rng, 0.06, 0.2), "vel_gamma": _u(rng, 1.1, 1.6),
         "consonant_prob": _u(rng, 0.3, 0.8), "consonant_level": _u(rng, 0.15, 0.35), "legato_gap_s": _u(rng, 0.05, 0.12), "coart_s": _u(rng, 0.05, 0.1),
         "diphthong_prob": _u(rng, 0.1, 0.4), "vowels": ["a", "e", "i", "o", "u", "@"], "vowel_mode": "lyric",
         "chop": False}
    sex = "female" if female else "male"
    if kind == "ooh":
        v = _pick(rng, {"ooh": 0.45, "aah": 0.4, "hum": 0.15})
        p.update(vowels={"ooh": ["u", "o"], "aah": ["a", "@"], "hum": ["m"]}[v], vowel_mode="fixed",
                 consonant_prob=_u(rng, 0.0, 0.1), attack_s=_u(rng, 0.04, 0.08), breath=_u(rng, 0.08, 0.2))
        name = f"{sex} {v} vocal"
    elif kind == "chop":
        k = int(rng.integers(2, 6))
        p.update(chop=True, vowels=[str(v) for v in rng.choice(["a", "e", "i", "o", "u"], k, replace=False)],
                 vowel_mode="per_note", formant_scale=_u(rng, 0.85, 1.35), vib_depth_cents=0.0, scoop_cents=0.0,
                 attack_s=_u(rng, 0.002, 0.006), release_s=_u(rng, 0.015, 0.06), consonant_prob=_u(rng, 0.0, 0.5))
        name = f"{sex} vocal chop"
    else:
        name = f"{sex} lead vocal"
        # Style colour: breathy pop / r&b hooks, wider vibrato and pressed
        # (small open quotient) rock singing, straighter electronic toplines.
        if style in ("pop", "hiphop"):
            p["breath"] = _u(rng, 0.12, 0.28)
        elif style == "band":
            p.update(oq=_u(rng, 0.45, 0.55), vib_depth_cents=_u(rng, 30, 55))
        else:
            p.update(vib_depth_cents=_u(rng, 10, 30), scoop_cents=_u(rng, 0, 20))
    synth = {"engine": "vocal", "name": name, "params": p, "mix_trim_db": SYNTH_VOCAL_TRIM_DB}
    return _vocal_carrier(synth, kind, style, rng)


# Who carries the "vocal" melody. A formant synthesiser on top of real
# samples reads as "a synth line over everything" (user listening feedback
# 2026-12-19), and the library has no sung lyrics. So, per track (one
# decision for all vocal layers, hashed from the score seed):
# - mostly a real sampled melody instrument (sax, clarinet, trumpet, flute,
#   strings, vibraphone ...) plays the vocal line,
# - backing "ooh/aah" layers and a share of the leads use a real sung-vowel
#   multisample when one covers the note range (few exist: a male "ah",
#   NSynth voices), vocal chops are repitched real voice samples,
# - the formant synth stays as the minority fallback, SYNTH_VOCAL_TRIM_DB
#   lower in the mix.
SYNTH_VOCAL_TRIM_DB = -5.0
CHOP_TRIM_DB = -4.0
VOCAL_INSTRUMENT_P = {"band": 0.85, "pop": 0.85, "hiphop": 0.8, "house": 0.6, "techno": 0.6, "dnb": 0.6}
VOCAL_CARRIERS = {
    "band": ["reed", "brass", "flute", "strings"], "pop": ["reed", "flute", "brass", "strings", "mallet"],
    "hiphop": ["flute", "reed", "mallet", "brass", "epiano"],
}
VOCAL_CARRIERS_DEFAULT = ["flute", "reed", "mallet", "strings"]
_CARRIER_EXCLUDE = ["tuba", "pedal", "pizz", "stac", "trombone", "horn", "recorder", "tubular", "glockenspiel",
                    "xylophone", "balafon", "cello", "nsynth_valid/string", "nsynth_valid/mallet"]
REAL_VOICE_P = {"lead": 0.15, "ooh": 0.5, "chop": 0.75}  # share of layers that try a real voice sample first


def _vocal_carrier(synth: dict, kind: str, style: str, rng: np.random.Generator) -> dict:
    """Wrap the synthetic vocal preset: real voice sample -> sampled melody
    instrument (per-track gate) -> formant synth, each the fallback of the former."""
    try:
        from gen.render.presets_sampler import sampler_preset
    except ImportError:
        return synth
    out = synth
    if kind != "chop":
        fams = VOCAL_CARRIERS.get(style, VOCAL_CARRIERS_DEFAULT)
        out = sampler_preset({"mode": "pitched", "family": fams, "exclude": _CARRIER_EXCLUDE, "max_mean_shift": 4.0},
                             fallback=out, rng=rng, name=f"sampled melody instrument ({synth['name']} line)",
                             track_gate=VOCAL_INSTRUMENT_P.get(style, 0.6), gate_key="vocal", track_pick=True,
                             release_s=_u(rng, 0.06, 0.2), vel_gamma=_u(rng, 0.7, 1.1))
    if rng.random() < REAL_VOICE_P[kind]:
        q = {"mode": "pitched", "family": "vocal"}
        if kind == "chop":  # chops are repitched voice samples in real productions, too
            q["exclude"] = ["synthetic"]
        else:
            q.update(exclude=["synthetic"], max_mean_shift=3.0)
        out = sampler_preset(q, fallback=out, rng=rng, name=f"sampled voice ({synth['name']})",
                             release_s=_u(rng, 0.03, 0.08) if kind == "chop" else _u(rng, 0.08, 0.25),
                             vel_gamma=_u(rng, 0.7, 1.1))
        if kind == "chop":  # short stabs measure quieter than they sound: keep them behind the beat
            out["mix_trim_db"] = CHOP_TRIM_DB
    return out


# ── FX ───────────────────────────────────────────────────────────────────────


def _fx(role: str, rng: np.random.Generator) -> dict:
    """Riser / downlifter / impact / noise-sweep preset."""
    fx: dict = {}
    if role == "fx_riser":
        tonal = rng.random() < 0.5
        p = {"kind": "riser", "noise_mix": _u(rng, 0.4, 1.0), "tone_mix": _u(rng, 0.3, 0.8) if tonal else 0.0,
             "n_saws": int(rng.integers(1, 8)), "detune_cents": _u(rng, 8, 30), "pitch_rise_st": _u(rng, 12, 36),
             "f_lo": _u(rng, 150, 600), "f_hi": _u(rng, 5000, 14000), "res": _u(rng, 0.0, 0.6),
             "bp": bool(rng.random() < 0.3), "filter_shape": _u(rng, 1.0, 2.5), "level_shape": _u(rng, 0.6, 1.6),
             "start_db": _u(rng, -36, -18), "end_fade_ms": _u(rng, 5, 40)}
        name = "supersaw riser" if tonal else "white noise riser"
    elif role == "fx_downlifter":
        tonal = rng.random() < 0.4
        p = {"kind": "downlifter", "noise_mix": _u(rng, 0.5, 1.0), "tone_mix": _u(rng, 0.3, 0.7) if tonal else 0.0,
             "n_saws": int(rng.integers(1, 5)), "detune_cents": _u(rng, 8, 25), "pitch_fall_st": _u(rng, 12, 36),
             "f_hi": _u(rng, 6000, 14000), "f_lo": _u(rng, 150, 500), "res": _u(rng, 0.0, 0.4),
             "filter_shape": _u(rng, 0.4, 0.9), "level_shape": _u(rng, 0.5, 1.0), "end_db": _u(rng, -45, -25)}
        name = "tonal downlifter" if tonal else "noise downlifter"
    elif role == "fx_impact":
        p = {"kind": "impact", "boom_f0": _u(rng, 90, 180), "boom_f1": _u(rng, 30, 50), "boom_drop_s": _u(rng, 0.04, 0.2),
             "boom_decay_s": _u(rng, 0.6, 2.5), "noise_lp": _u(rng, 1500, 7000), "noise_decay_s": _u(rng, 0.08, 0.4),
             "burst_mix": _u(rng, 0.2, 0.7), "tail_decay_s": _u(rng, 1.5, 4.5), "tail_mix": _u(rng, 0.1, 0.4),
             "tail_lp": _u(rng, 1500, 5000)}
        name = "boom impact"
        fx["hpf_hz"] = _u(rng, 0.0, 25.0)
    else:
        p = {"kind": "sweep", "direction": "up" if rng.random() < 0.6 else "down",
             "filter": _pick(rng, {"bp": 0.5, "lp": 0.3, "hp": 0.2}), "f_lo": _u(rng, 200, 800),
             "f_hi": _u(rng, 4000, 14000), "res": _u(rng, 0.1, 0.6), "depth_db": _u(rng, -24, -10),
             "filter_shape": _u(rng, 0.7, 1.5)}
        name = f"{p['filter']} noise sweep {p['direction']}"
    p["vel_gamma"] = _u(rng, 0.8, 1.2)
    return {"engine": "fx", "name": name, "params": p, "fx": fx}


def make_misc_preset(role: str, style: str, rng: np.random.Generator) -> dict:
    """Random preset for guitar_strum, guitar_riff, vocal and fx_* roles."""
    if role in ("guitar_strum", "guitar_riff"):
        return _guitar(role, style, rng)
    if role == "vocal":
        return _vocal(style, rng)
    return _fx(role, rng)
