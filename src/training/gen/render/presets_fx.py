"""Per-layer effect defaults (`preset["fx"]`), randomised per role and style.

Schema of `preset["fx"]` (all keys optional; `layer_fx.apply_layer_fx` reads it):

    hpf_hz      static high-pass (Hz, 0 = off), 12 dB/oct
    lpf_hz      static low-pass (Hz, 0 = off), 12 dB/oct
    eq          list of {"type": "peak"|"lowshelf"|"highshelf", "f": Hz, "g_db": dB, "q": Q}
    tone        same format: the role's standard mix EQ (mud dip, air shelf, presence)
    drive       {"amount": 0..1, "kind": "tanh"|"asym"|"fold"}  (static; automation `drive` adds)
    post_lpf_hz low-pass after the drive (Hz, 0 = off), 24 dB/oct (amp cabinet)
    filter      {"base": 0..1, "res": 0..1, "stages": 1|2}  base cutoff/resonance used
                when the layer has `cutoff`/`resonance` automation (normalised like score.py)
    comp        {"thresh_db", "ratio", "attack_ms", "release_ms"}  per-layer compressor
    chorus      {"mix": 0..0.5, "rate_hz", "depth_ms", "base_ms"}  stereo chorus
    delay       {"beats": 0.5|0.75|1.0|0.375, "feedback": 0..0.45, "mix_db": -24..-12,
                 "lp_hz", "hp_hz", "pingpong": bool}  tempo-synced echo (see layer_fx)
    reverb      {"send": 0..1, "decay_s", "damp_hz", "predelay_ms", "size": 0..1}
    width       0..1 stereo width of stereo engine output (1 = as rendered, 0 = mono)
    level_db    trim on top of the role level in the mixer

Delay design (the brief: tails must not look like new strikes at random
places): delays are tempo-synced only (1/8, dotted 1/8, 1/4, dotted 1/4),
the first echo is at least 12 dB below the dry signal, feedback <= 0.45 and
each repeat is low-passed, so echoes sit on the beat grid and decay fast.
They are only used on melodic roles where echoes are a normal production
choice (lead, pluck, arp, vocal, guitar riffs, some chords).
"""

from __future__ import annotations

import numpy as np

from gen.score import DRUM_ROLES, FX_ROLES

# Roles that may get a tempo-synced delay.
DELAY_ROLES = ("lead", "pluck", "arp", "vocal", "guitar_riff", "chords")

# Reverb send ranges per role (lo, hi).
_REVERB_SEND = {
    "kick": (0.0, 0.05), "snare": (0.05, 0.35), "clap": (0.1, 0.4), "rim": (0.05, 0.3),
    "hat_closed": (0.0, 0.15), "hat_open": (0.0, 0.2), "ride": (0.02, 0.2), "crash": (0.05, 0.25),
    "tom_low": (0.05, 0.3), "tom_mid": (0.05, 0.3), "tom_high": (0.05, 0.3),
    "shaker": (0.0, 0.2), "perc": (0.05, 0.35), "tambourine": (0.0, 0.2),
    "bass": (0.0, 0.03), "sub_bass": (0.0, 0.0),
    "pad": (0.2, 0.6), "chords": (0.08, 0.4), "piano": (0.1, 0.35), "organ": (0.05, 0.3),
    "pluck": (0.1, 0.45), "arp": (0.1, 0.45), "lead": (0.08, 0.4),
    "guitar_strum": (0.05, 0.3), "guitar_riff": (0.05, 0.3), "vocal": (0.15, 0.45),
    "fx_riser": (0.2, 0.6), "fx_downlifter": (0.2, 0.6), "fx_impact": (0.3, 0.7), "fx_noise_sweep": (0.2, 0.6),
}

# Static high-pass ranges (Hz) per role: keeps the low end for kick/bass.
_HPF = {
    "kick": (0, 0), "bass": (0, 30), "sub_bass": (0, 0), "tom_low": (30, 50),
    "snare": (70, 150), "clap": (120, 280), "rim": (150, 300), "hat_closed": (300, 800), "hat_open": (300, 700),
    "ride": (250, 600), "crash": (200, 450), "shaker": (400, 1000), "tambourine": (400, 900), "perc": (90, 260),
    "tom_mid": (40, 80), "tom_high": (60, 110),
    "pad": (150, 350), "chords": (140, 320), "piano": (70, 160), "organ": (120, 260),
    "pluck": (130, 350), "arp": (150, 400), "lead": (130, 350), "guitar_strum": (130, 260),
    "guitar_riff": (90, 170), "vocal": (90, 180),
}

# Standard mix moves (measured 2026-12-19 against real music: the raw mixes
# had +4..+9 dB too much energy at 250-900 Hz and too little above 3 kHz).
# "Mud" dip: broad peak cut (f range Hz, gain range dB) per role.
_MUD_DIP = {
    "kick": ((250, 450), (-7.0, -3.0)), "bass": ((200, 420), (-4.0, -1.0)),
    "tom_low": ((250, 450), (-5.0, -2.0)), "tom_mid": ((300, 500), (-5.0, -2.0)), "tom_high": ((350, 600), (-4.0, -1.0)),
    "snare": ((350, 700), (-3.0, 0.0)),
    "pad": ((250, 600), (-5.0, -2.0)), "chords": ((250, 600), (-5.0, -1.5)), "piano": ((250, 550), (-4.5, -1.5)),
    "organ": ((250, 600), (-5.0, -2.0)), "pluck": ((300, 700), (-4.0, -1.0)), "arp": ((300, 700), (-4.0, -1.0)),
    "lead": ((300, 800), (-4.0, -1.0)), "guitar_strum": ((220, 500), (-6.0, -2.5)),
    "guitar_riff": ((250, 600), (-5.5, -2.0)), "vocal": ((220, 500), (-4.5, -1.5)),
}
# "Air" / presence: high shelf (f range Hz, gain range dB) per role.
_AIR = {
    "snare": ((4000, 8000), (0.0, 4.0)), "clap": ((4000, 8000), (0.0, 3.0)),
    "hat_closed": ((6000, 10000), (0.0, 3.0)), "hat_open": ((6000, 10000), (0.0, 3.0)),
    "ride": ((6000, 10000), (0.0, 3.0)), "crash": ((6000, 10000), (0.0, 3.0)),
    "pad": ((3500, 7000), (1.5, 6.0)), "chords": ((3500, 7000), (1.5, 5.5)), "piano": ((3500, 7000), (1.0, 5.0)),
    "organ": ((3000, 6000), (1.0, 4.5)), "pluck": ((4000, 8000), (0.5, 4.0)), "arp": ((4000, 8000), (0.5, 4.0)),
    "lead": ((4000, 8000), (0.0, 3.5)), "guitar_strum": ((3500, 7000), (1.5, 5.5)),
    "guitar_riff": ((3000, 6000), (0.5, 4.0)), "vocal": ((5000, 9000), (0.0, 3.0)),
}
# Kick beater click / bass string presence: peak boost (f range Hz, gain range dB).
_PRESENCE = {"kick": ((2500, 5000), (1.0, 5.0)), "bass": ((700, 2500), (0.0, 4.0))}


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Uniform float in [lo, hi] as a plain Python float (JSON-friendly)."""
    return float(lo + (hi - lo) * rng.random())


def default_fx(role: str, style: str, rng: np.random.Generator) -> dict:
    """Random, musical per-layer fx block for `role` in `style`."""
    fx: dict = {}
    lo, hi = _HPF.get(role, (40, 120))
    fx["hpf_hz"] = _u(rng, lo, hi) if hi > 0 else 0.0
    fx["lpf_hz"] = 0.0
    # Small corrective / character EQ: one or two gentle bands.
    eq = []
    for _ in range(int(rng.integers(0, 3))):
        kind = str(rng.choice(["peak", "lowshelf", "highshelf"]))
        f = {"peak": _u(rng, 200, 6000), "lowshelf": _u(rng, 80, 300), "highshelf": _u(rng, 3000, 10000)}[kind]
        eq.append({"type": kind, "f": f, "g_db": _u(rng, -3, 3), "q": _u(rng, 0.5, 1.5)})
    fx["eq"] = eq
    # Standard mix moves per role (see the tables): engines read `eq` only, so
    # these live in a separate list that sampled presets with their own `eq` keep.
    tone = []
    if role in _MUD_DIP:
        (f0, f1), (g0, g1) = _MUD_DIP[role]
        tone.append({"type": "peak", "f": _u(rng, f0, f1), "g_db": _u(rng, g0, g1), "q": _u(rng, 0.6, 1.0)})
    if role in _AIR:
        (f0, f1), (g0, g1) = _AIR[role]
        tone.append({"type": "highshelf", "f": _u(rng, f0, f1), "g_db": _u(rng, g0, g1), "q": 0.7071})
    if role in _PRESENCE:
        (f0, f1), (g0, g1) = _PRESENCE[role]
        tone.append({"type": "peak", "f": _u(rng, f0, f1), "g_db": _u(rng, g0, g1), "q": _u(rng, 0.7, 1.2)})
    fx["tone"] = tone
    # Drive: more in electronic styles and on bass/lead, little on acoustic.
    edm = style in ("house", "techno", "dnb")
    p_drive = 0.5 if (edm and role in ("bass", "lead", "kick", "snare", "clap", "arp", "pluck")) else 0.15
    if role in FX_ROLES or role == "sub_bass":
        p_drive = 0.0
    if rng.random() < p_drive:
        fx["drive"] = {"amount": _u(rng, 0.05, 0.45), "kind": str(rng.choice(["tanh", "asym", "fold"], p=[0.6, 0.3, 0.1]))}
    # Filter base for cutoff automation.
    fx["filter"] = {"base": _u(rng, 0.85, 1.0), "res": _u(rng, 0.05, 0.4), "stages": int(rng.choice([1, 2]))}
    # Per-layer compression on drums / bass / vocals sometimes.
    if role in DRUM_ROLES + ("bass", "vocal", "piano", "guitar_strum") and rng.random() < 0.4:
        fx["comp"] = {"thresh_db": _u(rng, -24, -10), "ratio": _u(rng, 2, 5),
                      "attack_ms": _u(rng, 3, 30), "release_ms": _u(rng, 60, 250)}
    # Chorus on pads / keys / some leads and clean guitars.
    if role in ("pad", "chords", "lead", "pluck", "guitar_strum", "organ", "arp") and rng.random() < 0.35:
        fx["chorus"] = {"mix": _u(rng, 0.15, 0.45), "rate_hz": _u(rng, 0.15, 1.2),
                        "depth_ms": _u(rng, 1.0, 4.0), "base_ms": _u(rng, 8, 18)}
    # Tempo-synced delay on melodic roles only (see module docstring).
    if role in DELAY_ROLES and rng.random() < (0.45 if role != "chords" else 0.15):
        fx["delay"] = {"beats": float(rng.choice([0.5, 0.75, 1.0, 0.375, 1.5])),
                       "feedback": _u(rng, 0.15, 0.45), "mix_db": _u(rng, -22, -12),
                       "lp_hz": _u(rng, 2000, 6000), "hp_hz": _u(rng, 150, 500),
                       "pingpong": bool(rng.random() < 0.5)}
    # Reverb send.
    rlo, rhi = _REVERB_SEND.get(role, (0.05, 0.3))
    long_tail = role in ("pad", "fx_riser", "fx_downlifter", "fx_impact", "fx_noise_sweep")
    fx["reverb"] = {"send": _u(rng, rlo, rhi),
                    "decay_s": _u(rng, 1.5, 4.5) if long_tail else _u(rng, 0.6, 2.8),
                    "damp_hz": _u(rng, 5000, 12000), "predelay_ms": _u(rng, 0, 15), "size": _u(rng, 0.3, 1.0)}
    fx["width"] = _u(rng, 0.6, 1.0) if role not in ("kick", "bass", "sub_bass", "snare") else _u(rng, 0.0, 0.3)
    fx["level_db"] = _u(rng, -1.5, 1.5)  # per-layer balance spread around the role level
    return fx
