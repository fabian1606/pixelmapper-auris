"""Feature registry: every statistic is a function TrackData -> {key: value}.

Conventions
  * keys start with "m." (needs only the common mel + beats: available for
    Harmonix too) or "a." (needs audio: high-res onsets / chroma);
  * a float value is a scalar statistic, a 1-d numpy array is a histogram
    (non-negative, sums to 1) compared with Jensen-Shannon;
  * a feature returns {} (or omits keys) when the track is too short / has no
    grid; missing values become NaN downstream.
Bump `version` of a feature when its output changes: the cache key includes
`registry_version()` so stale features are recomputed automatically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from gen.realism.trackdata import TrackData

COMMON_VERSION = 1  # bump when feats/common.py changes behaviour


@dataclass
class Feature:
    """One registered statistic group."""

    name: str
    fn: Callable[[TrackData], dict]
    needs: tuple[str, ...]  # subset of ("hr", "chroma")
    version: int
    segment: bool  # also computed on 16-bar segments
    desc: str


REGISTRY: dict[str, Feature] = {}


def register(name: str, needs: tuple[str, ...] = (), version: int = 1, segment: bool = True, desc: str = ""):
    """Decorator that adds a feature function to the registry."""

    def deco(fn):
        REGISTRY[name] = Feature(name, fn, tuple(needs), version, segment, desc or (fn.__doc__ or "").strip())
        return fn

    return deco


def registry_version() -> str:
    """Short hash over all feature names + versions (part of the cache key)."""
    s = f"common{COMMON_VERSION};" + ";".join(f"{k}:{v.version}" for k, v in sorted(REGISTRY.items()))
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def compute_all(td: TrackData, segment: bool = False) -> dict:
    """Runs every applicable feature; a failing feature is logged and skipped."""
    out: dict = {}
    for f in REGISTRY.values():
        if segment and not f.segment:
            continue
        if "hr" in f.needs and td.hr is None:
            continue
        if "chroma" in f.needs and td.chroma is None:
            continue
        try:
            res = f.fn(td)
        except Exception as e:  # noqa: BLE001 - one broken statistic must not kill the run
            print(f"[feats] {f.name} failed: {type(e).__name__}: {e}")
            continue
        for k, v in res.items():
            if isinstance(v, np.ndarray):
                out[k] = v.astype(np.float64)
            elif v is not None and np.isfinite(v):
                out[k] = float(v)
    return out
