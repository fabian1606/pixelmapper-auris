"""Subtractive-synth preset builders for poly roles: pad, chord stabs,
pluck, arp. Ranges are documented in presets_synth.py."""

from __future__ import annotations

import numpy as np

from gen.render.presets_synth_util import ch, env, lu, preset, u


def _vel(rng: np.random.Generator, lo: float, hi: float) -> dict:
    """Velocity response block."""
    return {"sens": u(rng, lo, hi), "curve": u(rng, 1.2, 2.0)}


def make_pad(style: str, rng: np.random.Generator) -> dict:
    """Slow pads: supersaw, PWM, warm detuned saws, soft triangle/'glass'."""
    w = {"house": [0.35, 0.25, 0.25, 0.15], "techno": [0.25, 0.25, 0.3, 0.2], "dnb": [0.35, 0.3, 0.2, 0.15],
         "hiphop": [0.1, 0.3, 0.3, 0.3], "pop": [0.35, 0.25, 0.25, 0.15], "band": [0.15, 0.3, 0.35, 0.2]}[style]
    kind = ch(rng, ["supersaw", "pwm", "warm", "glass"], w)
    if kind == "supersaw":
        oscs = [{"shape": "saw", "level": 1.0, "voices": int(ch(rng, [5, 7, 9])), "detune": u(rng, 0.1, 0.35),
                 "spread": u(rng, 0.6, 1.0)}]
    elif kind == "pwm":
        oscs = [{"shape": "pulse", "level": 1.0, "voices": 2, "detune": u(rng, 0.05, 0.15), "spread": u(rng, 0.4, 1.0),
                 "pw": u(rng, 0.3, 0.5), "pwm_depth": u(rng, 0.1, 0.35), "pwm_rate": u(rng, 0.2, 1.5)}]
    elif kind == "warm":
        oscs = [{"shape": "saw", "level": 1.0, "voices": int(ch(rng, [2, 3])), "detune": u(rng, 0.06, 0.2),
                 "spread": u(rng, 0.4, 0.9)},
                {"shape": "tri", "level": u(rng, 0.0, 0.6), "semi": -12.0}]
    else:
        oscs = [{"shape": "tri", "level": 1.0, "voices": 3, "detune": u(rng, 0.03, 0.12), "spread": u(rng, 0.5, 1.0)},
                {"shape": "sine", "level": u(rng, 0.2, 0.6), "semi": 12.0}]
    return preset("subtractive", f"{kind} pad", {
        "oscs": oscs, "noise": u(rng, 0.0, 0.02),
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 600, 4000), "res": u(rng, 0.0, 0.3),
                   "stages": int(ch(rng, [1, 2])), "env_oct": u(rng, 0.0, 1.2), "keytrack": u(rng, 0.2, 0.6),
                   "vel_oct": u(rng, 0.0, 0.6), "lfo_rate": lu(rng, 0.05, 0.4), "lfo_oct": u(rng, 0.0, 0.6)},
        "fenv": env(lu(rng, 0.2, 2.0), lu(rng, 0.5, 3.0), u(rng, 0.3, 0.8), lu(rng, 0.5, 2.5)),
        "amp": env(lu(rng, 0.08, 1.5), 1.0, u(rng, 0.8, 1.0), lu(rng, 0.4, 2.5)),
        "vibrato": {"rate": u(rng, 3, 6), "cents": u(rng, 0, 6), "delay": 0.5},
        "vel": _vel(rng, 0.2, 0.5),
    })


def make_stab(style: str, rng: np.random.Generator) -> dict:
    """Chord stabs: house saw/square stabs, techno dub stabs (dark, short,
    resonant), dnb reese-ish detuned stabs, soft poly-synth chords."""
    kind = {"house": ch(rng, ["house", "poly"], [0.7, 0.3]), "techno": ch(rng, ["dub", "house"], [0.75, 0.25]),
            "dnb": ch(rng, ["reese", "poly"], [0.5, 0.5])}.get(style, ch(rng, ["poly", "house"], [0.7, 0.3]))
    if kind == "dub":
        oscs = [{"shape": ch(rng, ["saw", "square"]), "level": 1.0},
                {"shape": "saw", "level": u(rng, 0.3, 0.9), "cents": u(rng, 5, 15)}]
        flt = {"cutoff_hz": lu(rng, 300, 1200), "res": u(rng, 0.2, 0.55), "stages": 2, "env_oct": u(rng, 1.0, 3.0)}
        amp = env(0.002, lu(rng, 0.12, 0.4), u(rng, 0.0, 0.2), lu(rng, 0.05, 0.2))
        fenv = env(0.001, lu(rng, 0.05, 0.25), 0.0, 0.1)
        name = "dub chord stab"
    elif kind == "reese":
        oscs = [{"shape": "saw", "level": 1.0, "voices": 2, "detune": u(rng, 0.1, 0.3), "spread": u(rng, 0.3, 0.8)}]
        flt = {"cutoff_hz": lu(rng, 500, 2000), "res": u(rng, 0.0, 0.3), "stages": 2, "env_oct": u(rng, 0.5, 2.0)}
        amp = env(0.003, lu(rng, 0.2, 0.8), u(rng, 0.2, 0.6), lu(rng, 0.1, 0.4))
        fenv = env(0.002, lu(rng, 0.1, 0.5), u(rng, 0.1, 0.4), 0.2)
        name = "reese chord stab"
    elif kind == "house":
        oscs = [{"shape": ch(rng, ["saw", "square"]), "level": 1.0, "voices": int(ch(rng, [1, 3])),
                 "detune": u(rng, 0.05, 0.2), "spread": u(rng, 0.3, 0.8)}]
        flt = {"cutoff_hz": lu(rng, 800, 3500), "res": u(rng, 0.0, 0.35), "stages": int(ch(rng, [1, 2])),
               "env_oct": u(rng, 0.8, 2.5)}
        amp = env(0.002, lu(rng, 0.1, 0.5), u(rng, 0.0, 0.5), lu(rng, 0.05, 0.3))
        fenv = env(0.001, lu(rng, 0.05, 0.3), u(rng, 0.0, 0.3), 0.1)
        name = "house synth stab"
    else:
        oscs = [{"shape": "saw", "level": 1.0, "voices": int(ch(rng, [3, 5])), "detune": u(rng, 0.05, 0.2),
                 "spread": u(rng, 0.4, 0.9)},
                {"shape": "pulse", "level": u(rng, 0.0, 0.6), "pw": u(rng, 0.3, 0.5), "semi": -12.0}]
        flt = {"cutoff_hz": lu(rng, 900, 3500), "res": u(rng, 0.0, 0.25), "stages": 2, "env_oct": u(rng, 0.3, 1.5)}
        amp = env(lu(rng, 0.003, 0.05), lu(rng, 0.5, 2.0), u(rng, 0.5, 0.9), lu(rng, 0.2, 0.8))
        fenv = env(0.005, lu(rng, 0.2, 1.0), u(rng, 0.3, 0.7), 0.3)
        name = "poly synth chords"
    flt.update({"mode": "lp", "keytrack": u(rng, 0.3, 0.7), "vel_oct": u(rng, 0.3, 1.2)})
    return preset("subtractive", name, {"oscs": oscs, "filter": flt, "fenv": fenv, "amp": amp,
                                        "drive": u(rng, 0.0, 0.3), "vel": _vel(rng, 0.4, 0.8)})


def _plucky(rng: np.random.Generator, name: str, short: bool) -> dict:
    """Shared pluck / arp voice: bright attack, short filter + amp decay."""
    shape = ch(rng, ["saw", "square", "pulse", "supersaw", "tri"], [0.35, 0.2, 0.15, 0.2, 0.1])
    if shape == "supersaw":
        oscs = [{"shape": "saw", "level": 1.0, "voices": int(ch(rng, [5, 7])), "detune": u(rng, 0.08, 0.3),
                 "spread": u(rng, 0.5, 1.0)}]
    else:
        oscs = [{"shape": shape, "level": 1.0, "pw": u(rng, 0.15, 0.5)}]
        if rng.random() < 0.4:
            oscs.append({"shape": ch(rng, ["saw", "square", "sine"]), "level": u(rng, 0.2, 0.7),
                         "semi": float(ch(rng, [12, 7, 0, 19])), "cents": u(rng, -8, 8)})
    dmax = 0.35 if short else 0.9
    return preset("subtractive", f"{shape} {name}", {
        "oscs": oscs,
        "filter": {"mode": "lp", "cutoff_hz": lu(rng, 250, 1500), "res": u(rng, 0.0, 0.5),
                   "stages": int(ch(rng, [1, 2])), "env_oct": u(rng, 2.0, 5.0), "keytrack": u(rng, 0.4, 1.0),
                   "vel_oct": u(rng, 0.5, 1.5)},
        "fenv": env(0.001, lu(rng, 0.04, dmax * 0.6), u(rng, 0.0, 0.15), 0.1),
        "amp": env(0.001, lu(rng, 0.1, dmax), u(rng, 0.0, 0.25), lu(rng, 0.05, 0.4)),
        "drive": u(rng, 0.0, 0.25), "vel": _vel(rng, 0.4, 0.85),
    })


def make_pluck(style: str, rng: np.random.Generator) -> dict:
    """Pluck synth (poly), medium decay."""
    return _plucky(rng, "pluck", short=False)


def make_arp(style: str, rng: np.random.Generator) -> dict:
    """Arp synth (poly), shorter and often brighter than a pluck."""
    p = _plucky(rng, "arp", short=True)
    p["params"]["filter"]["cutoff_hz"] *= u(rng, 1.0, 2.0)
    return p
