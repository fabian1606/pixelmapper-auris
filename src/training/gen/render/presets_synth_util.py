"""Small helpers shared by the synth preset builders (JSON-friendly values)."""

from __future__ import annotations

import math

import numpy as np


def u(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Uniform float in [lo, hi] as a plain Python float."""
    return float(lo + (hi - lo) * rng.random())


def lu(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Log-uniform float in [lo, hi] (for frequencies and times)."""
    return float(math.exp(u(rng, math.log(lo), math.log(hi))))


def ch(rng: np.random.Generator, options: list, p: list[float] | None = None):
    """Random choice returning a plain Python value (weights optional)."""
    if p is not None:
        w = np.asarray(p, dtype=np.float64)
        i = int(rng.choice(len(options), p=w / w.sum()))
    else:
        i = int(rng.integers(0, len(options)))
    return options[i]


def env(a: float, d: float, s: float, r: float) -> dict:
    """ADSR dict as used by the subtractive engine."""
    return {"a": float(a), "d": float(d), "s": float(s), "r": float(r)}


def pick_weighted(rng: np.random.Generator, table: dict[str, float]) -> str:
    """Key of `table` drawn with the table values as weights."""
    keys = list(table)
    return ch(rng, keys, [table[k] for k in keys])


def preset(engine: str, name: str, params: dict, fx: dict | None = None) -> dict:
    """Preset dict in the format `presets.make_preset` expects."""
    out = {"engine": engine, "name": name, "params": params}
    if fx:
        out["fx"] = fx
    return out
