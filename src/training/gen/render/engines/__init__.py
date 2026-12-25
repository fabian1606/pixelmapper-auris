"""Instrument engines (one module each); see `base.py` for the interface.

`get_engine(name)` imports the engine module lazily and returns its
`render(preset, notes, ctx)` function.
"""

from __future__ import annotations

import importlib

# Engine name (preset["engine"]) -> module in this package.
ENGINE_MODULES = {
    "drum_synth": "drums",
    "sampler": "sampler",
    "subtractive": "subtractive",
    "fm": "fm",
    "organ": "organ",
    "piano": "piano",
    "guitar": "guitar",
    "vocal": "vocal",
    "fx": "fx",
}


def get_engine(name: str):
    """Return the `render` function of engine `name` (KeyError if unknown)."""
    mod = importlib.import_module(f"gen.render.engines.{ENGINE_MODULES[name]}")
    return mod.render
