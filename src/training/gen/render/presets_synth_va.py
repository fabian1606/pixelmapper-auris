"""Subtractive-synth preset builders for mono roles: bass, sub_bass, lead.

Each builder returns a preset dict (see presets_synth_util.preset). Ranges
are documented in presets_synth.py.
"""

from __future__ import annotations

import numpy as np

from gen.render.presets_synth_util import ch, env, lu, pick_weighted, preset, u


def _vel(rng: np.random.Generator, lo: float = 0.4, hi: float = 0.85) -> dict:
    """Velocity response block."""
    return {"sens": u(rng, lo, hi), "curve": u(rng, 1.2, 2.0)}


# ── Bass ────────────────────────────────────────────────────────────────────


def acid_bass(rng: np.random.Generator) -> dict:
    """TB-303-style: one saw or square, 24 dB resonant LP, accent, slide."""
    shape = ch(rng, ["saw", "square"], [0.65, 0.35])
    return preset("subtractive", f"acid 303 bass ({shape})", {
        "mono": True, "glide_s": u(rng, 0.04, 0.09), "glide_mode": "legato",
        "oscs": [{"shape": shape, "level": 1.0}],
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 180, 700), "res": u(rng, 0.55, 0.85), "stages": 2,
                   "env_oct": u(rng, 1.8, 4.0), "keytrack": u(rng, 0.2, 0.5), "vel_oct": u(rng, 0.3, 1.0)},
        "fenv": env(0.001, u(rng, 0.12, 0.45), 0.0, 0.08),
        "amp": env(0.002, 1.0, u(rng, 0.8, 1.0), u(rng, 0.01, 0.04)),
        "accent": {"env_oct": u(rng, 0.6, 1.6), "res": u(rng, 0.05, 0.12), "gain_db": u(rng, 2, 5)},
        "drive": u(rng, 0.0, 0.5), "drive_kind": ch(rng, ["tanh", "asym"]), "vel": _vel(rng, 0.2, 0.5),
    })


def reese_bass(rng: np.random.Generator) -> dict:
    """DnB reese: 2-3 detuned saws with slow phasing, LP, optional drive."""
    n = int(ch(rng, [2, 3]))
    oscs = [{"shape": "saw", "level": 1.0, "cents": c, "drift_cents": u(rng, 3, 12), "drift_rate": u(rng, 0.08, 0.6)}
            for c in np.linspace(-u(rng, 8, 25), u(rng, 8, 25), n).tolist()]
    return preset("subtractive", "reese bass", {
        "mono": True, "glide_s": u(rng, 0.0, 0.08), "glide_mode": "legato",
        "oscs": oscs, "sub": u(rng, 0.2, 0.7),
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 250, 1400), "res": u(rng, 0.05, 0.35),
                   "stages": int(ch(rng, [1, 2])), "env_oct": u(rng, 0.0, 1.0), "keytrack": u(rng, 0.2, 0.6),
                   "vel_oct": u(rng, 0.0, 0.5), "lfo_rate": u(rng, 0.05, 0.5), "lfo_oct": u(rng, 0.0, 0.6)},
        "fenv": env(0.005, u(rng, 0.2, 0.8), u(rng, 0.3, 0.8), 0.2),
        "amp": env(u(rng, 0.002, 0.01), 0.5, u(rng, 0.85, 1.0), u(rng, 0.04, 0.15)),
        "drive": u(rng, 0.1, 0.6), "drive_kind": ch(rng, ["tanh", "asym", "fold"], [0.5, 0.3, 0.2]), "vel": _vel(rng, 0.1, 0.4),
    })


def analog_bass(rng: np.random.Generator, style: str) -> dict:
    """Saw / square / pulse bass with sub, 12-24 dB LP and a plucky filter env."""
    shape = ch(rng, ["saw", "square", "pulse", "tri"], [0.45, 0.25, 0.2, 0.1])
    plucky = rng.random() < 0.6
    mono = rng.random() < 0.6
    oscs = [{"shape": shape, "level": 1.0, "pw": u(rng, 0.15, 0.5)}]
    if rng.random() < 0.45:
        oscs.append({"shape": ch(rng, ["saw", "square"]), "level": u(rng, 0.3, 0.8),
                     "semi": float(ch(rng, [0, 0, 12, -12, 7])), "cents": u(rng, -12, 12)})
    name = {"saw": "saw bass", "square": "square bass", "pulse": "pulse bass", "tri": "soft tri bass"}[shape]
    return preset("subtractive", ("pluck " if plucky else "analog ") + name, {
        "mono": mono, "glide_s": u(rng, 0.0, 0.06) if mono else 0.0, "glide_mode": "legato",
        "oscs": oscs, "sub": u(rng, 0.0, 0.8), "sub_shape": ch(rng, ["sine", "square"], [0.8, 0.2]),
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 120, 900), "res": u(rng, 0.0, 0.45),
                   "stages": int(ch(rng, [1, 2], [0.3, 0.7])), "env_oct": u(rng, 1.5, 4.0) if plucky else u(rng, 0.3, 1.8),
                   "keytrack": u(rng, 0.2, 0.8), "vel_oct": u(rng, 0.3, 1.5)},
        "fenv": env(0.001, lu(rng, 0.06, 0.35) if plucky else lu(rng, 0.2, 0.8), u(rng, 0.0, 0.3), 0.1),
        "amp": env(u(rng, 0.001, 0.006), lu(rng, 0.2, 1.2), u(rng, 0.3, 0.9) if plucky else u(rng, 0.7, 1.0),
                   lu(rng, 0.02, 0.15)),
        "drive": u(rng, 0.0, 0.4) if style in ("house", "techno", "dnb") else u(rng, 0.0, 0.15),
        "vel": _vel(rng),
    })


def bass_808(rng: np.random.Generator) -> dict:
    """Hip-hop 808: sine with pitch glide between notes, long decay, saturation."""
    return preset("subtractive", "808 bass", {
        "mono": True, "glide_s": u(rng, 0.04, 0.16), "glide_mode": ch(rng, ["legato", "always"], [0.6, 0.4]),
        "phase_reset": True,
        "oscs": [{"shape": "sine", "level": 1.0}, {"shape": "tri", "level": u(rng, 0.0, 0.25)}],
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 400, 2500), "res": 0.0, "stages": 1, "env_oct": u(rng, 0.0, 1.5),
                   "keytrack": 0.5, "vel_oct": 0.3},
        "fenv": env(0.001, 0.08, 0.0, 0.1),
        "amp": env(0.002, lu(rng, 0.6, 2.5), u(rng, 0.0, 0.4), lu(rng, 0.04, 0.2)),
        "drive": u(rng, 0.1, 0.55), "drive_kind": ch(rng, ["tanh", "asym"]), "vel": _vel(rng, 0.2, 0.5),
    })


def finger_bass(rng: np.random.Generator) -> dict:
    """Band fallback for an electric bass: triangle/saw blend, fast pluck,
    low sustain, darker LP (synthetic stand-in; real samples preferred)."""
    return preset("subtractive", "synth finger bass", {
        "mono": True, "glide_s": 0.0,
        "oscs": [{"shape": "tri", "level": 1.0}, {"shape": "saw", "level": u(rng, 0.15, 0.5)}],
        "sub": u(rng, 0.1, 0.4),
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 300, 900), "res": u(rng, 0.0, 0.2), "stages": 2,
                   "env_oct": u(rng, 1.0, 2.2), "keytrack": 0.6, "vel_oct": u(rng, 0.8, 1.6)},
        "fenv": env(0.001, lu(rng, 0.05, 0.2), u(rng, 0.1, 0.3), 0.08),
        "amp": env(0.002, lu(rng, 0.6, 2.0), u(rng, 0.2, 0.5), lu(rng, 0.04, 0.1)),
        "drive": u(rng, 0.0, 0.25), "drive_kind": "asym", "vel": _vel(rng, 0.5, 0.8),
    })


def make_bass(style: str, rng: np.random.Generator) -> dict:
    """Bass preset for `style` (FM bass handled by the dispatcher)."""
    table = {
        "house": {"analog": 0.75, "acid": 0.1, "reese": 0.0, "808": 0.0, "finger": 0.15},
        "techno": {"analog": 0.55, "acid": 0.4, "reese": 0.05, "808": 0.0, "finger": 0.0},
        "dnb": {"analog": 0.3, "acid": 0.0, "reese": 0.6, "808": 0.1, "finger": 0.0},
        "hiphop": {"analog": 0.3, "acid": 0.0, "reese": 0.0, "808": 0.55, "finger": 0.15},
        "pop": {"analog": 0.65, "acid": 0.0, "reese": 0.0, "808": 0.15, "finger": 0.2},
        "band": {"analog": 0.25, "acid": 0.0, "reese": 0.0, "808": 0.0, "finger": 0.75},
    }[style]
    kind = pick_weighted(rng, table)
    if kind == "acid":
        return acid_bass(rng)
    if kind == "reese":
        return reese_bass(rng)
    if kind == "808":
        return bass_808(rng)
    if kind == "finger":
        return finger_bass(rng)
    return analog_bass(rng, style)


# ── Sub bass ────────────────────────────────────────────────────────────────


def make_sub_bass(style: str, rng: np.random.Generator) -> dict:
    """Clean sub: sine (+ a little triangle), soft saturation, mono, glide in hip-hop."""
    glide = style == "hiphop" or rng.random() < 0.2
    return preset("subtractive", "sine sub" if rng.random() < 0.6 else "warm sub", {
        "mono": True, "glide_s": u(rng, 0.03, 0.12) if glide else 0.0,
        "glide_mode": "always" if glide and rng.random() < 0.5 else "legato",
        "oscs": [{"shape": "sine", "level": 1.0}, {"shape": "tri", "level": u(rng, 0.0, 0.3)}],
        "phase_reset": True,
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 150, 400), "res": 0.0, "stages": 2, "env_oct": 0.0,
                   "keytrack": 0.0, "vel_oct": 0.0},
        "amp": env(u(rng, 0.002, 0.01), 1.0, u(rng, 0.85, 1.0), lu(rng, 0.03, 0.12)),
        "drive": u(rng, 0.0, 0.3), "vel": _vel(rng, 0.1, 0.4),
    })


# ── Lead ────────────────────────────────────────────────────────────────────


def make_lead(style: str, rng: np.random.Generator) -> dict:
    """Mono glide leads (saw / square / sine whistle) and poly supersaw leads."""
    w = {"house": [0.35, 0.2, 0.1, 0.35], "techno": [0.4, 0.3, 0.05, 0.25], "dnb": [0.4, 0.25, 0.1, 0.25],
         "hiphop": [0.15, 0.25, 0.45, 0.15], "pop": [0.3, 0.25, 0.1, 0.35], "band": [0.4, 0.4, 0.1, 0.1]}[style]
    kind = ch(rng, ["saw", "square", "whistle", "supersaw"], w)
    vib = {"rate": u(rng, 4.5, 6.5), "cents": u(rng, 0, 30), "delay": u(rng, 0.15, 0.5)}
    if kind == "supersaw":
        oscs = [{"shape": "saw", "level": 1.0, "voices": int(ch(rng, [5, 7, 9])), "detune": u(rng, 0.12, 0.4),
                 "spread": u(rng, 0.5, 1.0)}]
        mono = rng.random() < 0.3
    elif kind == "whistle":
        oscs = [{"shape": ch(rng, ["sine", "tri"]), "level": 1.0}]
        vib["cents"] = u(rng, 15, 45)
        mono = True
    else:
        shape = "saw" if kind == "saw" else "pulse"
        oscs = [{"shape": shape, "level": 1.0, "pw": u(rng, 0.2, 0.5), "pwm_depth": u(rng, 0, 0.2)},
                {"shape": shape, "level": u(rng, 0.0, 0.9), "cents": u(rng, 4, 15), "pw": u(rng, 0.2, 0.5),
                 "semi": float(ch(rng, [0, 0, 12, -12]))}]
        mono = rng.random() < 0.8
    bright = kind != "whistle"
    return preset("subtractive", {"saw": "saw lead", "square": "square lead", "whistle": "sine whistle lead",
                                  "supersaw": "supersaw lead"}[kind], {
        "mono": mono, "glide_s": u(rng, 0.02, 0.15) if mono else 0.0,
        "glide_mode": ch(rng, ["legato", "always"], [0.7, 0.3]),
        "oscs": oscs, "noise": u(rng, 0.0, 0.03),
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 1200, 6000) if bright else 6000.0, "res": u(rng, 0.0, 0.35),
                   "stages": int(ch(rng, [1, 2])), "env_oct": u(rng, 0.0, 2.0), "keytrack": u(rng, 0.3, 0.8),
                   "vel_oct": u(rng, 0.2, 1.0)},
        "fenv": env(0.002, lu(rng, 0.1, 0.6), u(rng, 0.2, 0.7), 0.2),
        "amp": env(u(rng, 0.002, 0.03), 0.5, u(rng, 0.7, 1.0), lu(rng, 0.05, 0.4)),
        "vibrato": vib, "drive": u(rng, 0.0, 0.35), "vel": _vel(rng, 0.3, 0.7),
    })
