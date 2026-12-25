"""Instrument presets: `make_preset(role, style, rng) -> dict`.

The result is a JSON-serialisable concrete sound for one layer:

    {"engine": <engine name, see engines/__init__.py>,
     "role": role, "style": style, "name": short human-readable label,
     "params": {... engine-specific ...},
     "fallback": {... another preset ...}   # only for engine "sampler"
     "fx": {... per-layer fx, see presets_fx.py ...}}

The composition side treats it as opaque. Randomisation is wide but stays
inside what is musical for the role/style (domain randomisation). Role
families are implemented in:
- presets_drums.py  drum roles (drum synth and/or sample playback)
- presets_synth.py  bass, sub_bass, pad, chords, piano, organ, pluck, arp, lead
- presets_misc.py   guitar_strum, guitar_riff, vocal, fx_* roles
"""

from __future__ import annotations

import numpy as np

from gen.render.presets_fx import default_fx
from gen.score import ALL_ROLES, DRUM_ROLES, FX_ROLES

STYLES = ("house", "techno", "dnb", "hiphop", "pop", "band")
DEFAULT_STYLE = "pop"
MISC_ROLES = ("guitar_strum", "guitar_riff", "vocal") + FX_ROLES


def normalise_style(style: str) -> str:
    """Map a genre key to a known style (unknown -> DEFAULT_STYLE)."""
    s = (style or "").lower()
    aliases = {"edm": "house", "trance": "techno", "drumandbass": "dnb", "drum_and_bass": "dnb",
               "jungle": "dnb", "rap": "hiphop", "trap": "hiphop", "rock": "band", "indie": "band"}
    s = aliases.get(s, s)
    return s if s in STYLES else DEFAULT_STYLE


def make_preset(role: str, style: str, rng: np.random.Generator) -> dict:
    """Random concrete preset for a layer of `role` in genre `style`.

    Unknown roles fall back to a generic "pluck" synth sound; unknown styles
    to `DEFAULT_STYLE`.
    """
    st = normalise_style(style)
    r = role if role in ALL_ROLES else "pluck"
    if r in DRUM_ROLES:
        from gen.render.presets_drums import make_drum_preset as fn
    elif r in MISC_ROLES:
        from gen.render.presets_misc import make_misc_preset as fn
    else:
        from gen.render.presets_synth import make_synth_preset as fn
    preset = fn(r, st, rng)
    # Layer fx: engine presets may pre-set some keys, the rest is randomised here.
    fx = default_fx(r, st, rng)
    fx.update(preset.get("fx", {}))
    preset["fx"] = fx
    preset["role"] = role
    preset["style"] = st
    return preset
