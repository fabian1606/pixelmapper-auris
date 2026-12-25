"""Preset builders for the FM, organ and piano engines. Ranges are
documented in presets_synth.py."""

from __future__ import annotations

import numpy as np

from gen.render.presets_synth_util import ch, lu, preset, u


def _op(ratio: float, level: float, a: float, d: float, s: float, d2: float, r: float, vel: float,
        ks: float = 0.0, detune_hz: float = 0.0) -> dict:
    """One FM operator dict."""
    return {"ratio": float(ratio), "level": float(level), "a": float(a), "d": float(d), "s": float(s),
            "d2": float(d2), "r": float(r), "vel": float(vel), "ks": float(ks), "detune_hz": float(detune_hz)}


_OFF = _op(1.0, 0.0, 0.001, 0.1, 0.0, 0.0, 0.1, 0.0)


def _trem(rng: np.random.Generator, p: float) -> dict | None:
    """Optional suitcase tremolo (stereo auto-pan)."""
    return {"rate": u(rng, 3.0, 6.0), "depth": u(rng, 0.15, 0.6)} if rng.random() < p else None


# ── FM ──────────────────────────────────────────────────────────────────────


def fm_epiano(rng: np.random.Generator, kind: str | None = None) -> dict:
    """Rhodes-like (body pair + 14:1 tine pair), Wurli-like (barky feedback
    pair) or bright DX e-piano."""
    kind = kind or ch(rng, ["rhodes", "wurli", "dx ep"], [0.55, 0.25, 0.2])
    rel = u(rng, 0.12, 0.4)
    if kind == "wurli":
        ops = [_op(1, 1.0, 0.001, u(rng, 0.4, 0.9), u(rng, 0.3, 0.6), u(rng, 1.8, 4.0), rel, 0.3, -0.1),
               _op(1, u(rng, 1.6, 3.2), 0.001, u(rng, 0.2, 0.5), u(rng, 0.15, 0.35), u(rng, 1.0, 3.0), rel, 1.0, -0.3),
               _op(1, u(rng, 0.0, 0.25), 0.001, 0.3, 0.2, 2.0, rel, 0.5, 0.0, u(rng, 0.3, 1.2)),
               _op(float(ch(rng, [3, 4, 5])), u(rng, 0.2, 0.8), 0.001, u(rng, 0.03, 0.1), 0.0, 0.0, 0.1, 0.9, -0.3)]
        p = {"ops": ops, "mods": [[0, 1], [2, 3]], "carriers": [0, 2], "fb": [1, u(rng, 0.15, 0.6)]}
    else:
        tine = u(rng, 0.6, 1.6) if kind == "rhodes" else u(rng, 1.4, 2.6)
        ops = [_op(1, 1.0, 0.001, u(rng, 0.6, 1.6), u(rng, 0.45, 0.75), u(rng, 3.0, 8.0), rel, 0.3, -0.1),
               _op(1, u(rng, 0.9, 2.2), 0.001, u(rng, 0.4, 1.2), u(rng, 0.2, 0.4), u(rng, 2.0, 5.0), rel,
                   u(rng, 0.6, 1.0), -0.35),
               _op(1, u(rng, 0.2, 0.5), 0.001, u(rng, 0.3, 0.8), u(rng, 0.05, 0.2), u(rng, 1.0, 3.0), rel, 0.6, 0.0,
                   u(rng, 0.2, 1.0)),
               _op(float(ch(rng, [14, 14, 13, 15, 11])), tine, 0.001, u(rng, 0.03, 0.14), 0.0, 0.0, 0.1, 0.95, -0.4)]
        p = {"ops": ops, "mods": [[0, 1], [2, 3]], "carriers": [0, 2]}
    p.update({"decay_ks": u(rng, -0.4, -0.15), "tremolo": _trem(rng, 0.5 if kind == "rhodes" else 0.3),
              "vel": {"sens": u(rng, 0.6, 0.85), "curve": u(rng, 1.3, 1.9)}})
    return preset("fm", kind, p)


def fm_bell(rng: np.random.Generator) -> dict:
    """FM bell / mallet: inharmonic modulator ratio, long ringing decay."""
    ops = [_op(1, 1.0, 0.001, u(rng, 0.2, 0.6), u(rng, 0.4, 0.7), u(rng, 2.0, 6.0), u(rng, 0.3, 1.0), 0.3, -0.1),
           _op(float(ch(rng, [3.5, 1.41, 2.76, 4.0, 7.0])), u(rng, 1.2, 3.5), 0.001, u(rng, 0.2, 0.8),
               u(rng, 0.2, 0.5), u(rng, 1.5, 4.0), 0.5, 0.8, -0.3),
           _op(float(ch(rng, [2.0, 3.0, 4.2, 5.4])), u(rng, 0.15, 0.5), 0.001, u(rng, 0.1, 0.4), 0.2,
               u(rng, 0.5, 2.0), 0.4, 0.5),
           _op(1.0, u(rng, 0.0, 1.0), 0.001, 0.2, 0.2, 1.0, 0.3, 0.7)]
    return preset("fm", "fm bell", {"ops": ops, "mods": [[0, 1], [2, 3]], "carriers": [0, 2],
                                    "decay_ks": u(rng, -0.4, -0.2), "vel": {"sens": u(rng, 0.5, 0.85), "curve": 1.5}})


def fm_bass(rng: np.random.Generator) -> dict:
    """DX bass: sustained carrier, decaying modulator index + feedback."""
    ops = [_op(1, 1.0, 0.002, u(rng, 0.3, 1.0), u(rng, 0.6, 0.95), 0.0, u(rng, 0.03, 0.1), 0.3),
           _op(float(ch(rng, [1.0, 0.5, 2.0, 1.0])), u(rng, 1.5, 4.0), 0.001, u(rng, 0.08, 0.4), u(rng, 0.05, 0.4),
               0.0, 0.08, 0.9, -0.3),
           _OFF, _OFF]
    return preset("fm", "fm bass", {"ops": ops, "mods": [[0, 1]], "carriers": [0], "fb": [1, u(rng, 0.0, 0.8)],
                                    "mono_cut": True, "decay_ks": -0.1,
                                    "vel": {"sens": u(rng, 0.3, 0.6), "curve": 1.5}})


def fm_pluck(rng: np.random.Generator) -> dict:
    """FM pluck / kalimba-ish key: fast decays everywhere."""
    dec = lu(rng, 0.25, 1.2)
    ops = [_op(1, 1.0, 0.001, dec, 0.0, 0.0, 0.1, 0.4),
           _op(float(ch(rng, [1, 2, 3, 4, 3.5])), u(rng, 1.0, 3.0), 0.001, lu(rng, 0.04, 0.3), 0.0, 0.0, 0.1, 0.9, -0.3),
           _op(float(ch(rng, [2, 4])), u(rng, 0.0, 0.4), 0.001, dec * 0.5, 0.0, 0.0, 0.1, 0.5),
           _op(1, u(rng, 0.0, 1.5), 0.001, 0.08, 0.0, 0.0, 0.1, 0.9)]
    return preset("fm", "fm pluck", {"ops": ops, "mods": [[0, 1], [2, 3]], "carriers": [0, 2],
                                     "decay_ks": u(rng, -0.3, 0.0), "vel": {"sens": u(rng, 0.5, 0.85), "curve": 1.5}})


# ── Organ ───────────────────────────────────────────────────────────────────

# Classic drawbar registrations (16' 5 1/3' 8' 4' 2 2/3' 2' 1 3/5' 1 1/3' 1').
REGISTRATIONS = ["888000000", "888800000", "868000000", "838000000", "888888888", "800000888",
                 "688600000", "008080800", "886000004", "807800000", "888600008", "668848588"]


def make_organ(style: str, rng: np.random.Generator) -> dict:
    """Tonewheel organ: B-3 style (rotary, drive) or a dry, clicky house organ."""
    house = style in ("house", "techno") and rng.random() < 0.7
    reg = [int(c) for c in ch(rng, REGISTRATIONS)]
    reg = [int(np.clip(v + ch(rng, [0, 0, 0, -1, 1]), 0, 8)) if v else 0 for v in reg]
    perc = {"harm": int(ch(rng, [2, 3], [0.4, 0.6])), "decay_s": float(ch(rng, [u(rng, 0.15, 0.3), u(rng, 0.5, 1.0)])),
            "level": u(rng, 0.4, 0.9)} if rng.random() < (0.8 if house else 0.45) else None
    if house:
        les = None if rng.random() < 0.6 else {"speed": "fast", "mix": u(rng, 0.4, 0.8)}
        drive = u(rng, 0.0, 0.2)
        name = "house organ"
    else:
        les = {"speed": ch(rng, ["slow", "fast"], [0.65, 0.35]), "mix": u(rng, 0.7, 1.0)} if rng.random() < 0.9 else None
        drive = u(rng, 0.1, 0.6) if style == "band" else u(rng, 0.0, 0.35)
        name = "b3 organ" + (" (rotary)" if les else "")
    return preset("organ", name, {
        "drawbars": reg, "click": u(rng, 0.3, 0.8) if house else u(rng, 0.05, 0.5), "perc": perc,
        "drive": drive, "drive_kind": ch(rng, ["asym", "tanh"]), "leslie": les,
        "release_s": u(rng, 0.008, 0.05), "tone_hz": float(ch(rng, [0.0, lu(rng, 3000, 9000)])),
        "vel": {"sens": u(rng, 0.0, 0.25)},
    })


# ── Piano ───────────────────────────────────────────────────────────────────


def make_piano(style: str, rng: np.random.Generator) -> dict:
    """Modal piano: grand, upright, bright (house / pop), felt/lo-fi, honky-tonk."""
    w = {"house": [0.3, 0.1, 0.55, 0.05, 0.0], "techno": [0.4, 0.1, 0.3, 0.2, 0.0],
         "dnb": [0.6, 0.1, 0.15, 0.15, 0.0], "hiphop": [0.3, 0.2, 0.05, 0.45, 0.0],
         "pop": [0.5, 0.15, 0.25, 0.1, 0.0], "band": [0.45, 0.35, 0.1, 0.03, 0.07]}[style]
    kind = ch(rng, ["grand piano", "upright piano", "bright piano", "felt piano", "honky-tonk piano"], w)
    p = {"b_scale": u(rng, 0.8, 1.25), "unison_cents": u(rng, 0.4, 1.3), "strike": 1.0 / u(rng, 7.0, 9.5),
         "bright_hz": lu(rng, 1100, 2300), "vel_oct": u(rng, 1.3, 2.3), "decay_scale": u(rng, 0.75, 1.3),
         "hf_damp": u(rng, 0.3, 1.0), "prompt_w": u(rng, 0.65, 0.88), "prompt_ratio": u(rng, 0.06, 0.16),
         "release_s": u(rng, 0.15, 0.4), "hammer": u(rng, 0.02, 0.06), "knock": u(rng, 0.01, 0.05),
         "width": u(rng, 0.3, 0.8), "una_corda": False,
         "vel": {"sens": u(rng, 0.75, 0.92), "curve": u(rng, 1.5, 2.0)}}
    if kind == "upright piano":
        p.update({"b_scale": u(rng, 1.4, 2.2), "unison_cents": u(rng, 1.0, 2.5), "bright_hz": lu(rng, 1000, 1800),
                  "decay_scale": u(rng, 0.5, 0.8), "width": u(rng, 0.2, 0.5)})
    elif kind == "bright piano":
        p.update({"bright_hz": lu(rng, 2300, 4200), "hf_damp": u(rng, 0.3, 0.7), "decay_scale": u(rng, 0.35, 0.8),
                  "vel": {"sens": u(rng, 0.55, 0.75), "curve": 1.4}})
    elif kind == "felt piano":
        p.update({"una_corda": True, "bright_hz": lu(rng, 600, 1100), "hammer": u(rng, 0.05, 0.1),
                  "decay_scale": u(rng, 0.5, 0.9), "vel_oct": u(rng, 0.8, 1.5)})
    elif kind == "honky-tonk piano":
        p.update({"unison_cents": u(rng, 4.0, 9.0), "b_scale": u(rng, 1.4, 2.0)})
    return preset("piano", kind, p)
