"""Small random helpers shared by the composition modules.

Every function takes the `np.random.Generator` explicitly so a track is a pure
function of its seed (no global random state anywhere in `compose/`).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def pick(rng: np.random.Generator, options: Sequence[Any], weights: Sequence[float] | None = None) -> Any:
    """One element of `options`, optionally weighted (weights need not sum to 1)."""
    if weights is None:
        return options[int(rng.integers(len(options)))]
    w = np.asarray(weights, dtype=np.float64)
    return options[int(rng.choice(len(options), p=w / w.sum()))]


def pick_weighted(rng: np.random.Generator, table: dict[Any, float]) -> Any:
    """One key of a {option: weight} table."""
    keys = list(table.keys())
    return pick(rng, keys, list(table.values()))


def chance(rng: np.random.Generator, p: float) -> bool:
    """True with probability `p`."""
    return bool(rng.random() < p)


def tnormal(rng: np.random.Generator, mean: float, sd: float, lo: float, hi: float) -> float:
    """Truncated normal by rejection (falls back to clipping after 50 tries)."""
    for _ in range(50):
        x = rng.normal(mean, sd)
        if lo <= x <= hi:
            return float(x)
    return float(np.clip(mean, lo, hi))


def mixture(rng: np.random.Generator, comps: Sequence[tuple[float, float, float]], lo: float, hi: float) -> float:
    """Sample from a mixture of truncated normals `[(weight, mean, sd), ...]`.

    Used for smooth (non-peaky) tempo and length distributions: a narrow
    component for the genre's mode plus a broad one covering the full range.
    """
    w = np.array([c[0] for c in comps], dtype=np.float64)
    i = int(rng.choice(len(comps), p=w / w.sum()))
    _, mean, sd = comps[i]
    return tnormal(rng, mean, sd, lo, hi)


def randint(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Uniform integer in [lo, hi] (inclusive)."""
    return int(rng.integers(lo, hi + 1))
