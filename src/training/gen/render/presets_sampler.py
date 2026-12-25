"""Helper to build "sampler" engine presets (used by drum and keys presets).

A sampler preset is

    {"engine": "sampler", "name": ..., "params": {
        "query": {"mode": "drum"|"pitched", "role": ..., "styles": [...],
                  "family": name or [names], "any_style": bool,
                  "exclude": [instrument-id substrings]},
        "pick": float in [0,1)        which sample / instrument (when no kit)
        "kit_pick": float in [0,1)    tie-break for the kit choice
        "use_kit": bool               one kit per track (seeded by score seed)
        "pool": int 1..6              round-robin pool size (drum mode)
        "vel_gamma": float            level curve vel ** gamma
        "vel_lp": bool                darken low velocities (one-pole LP)
        "release_s": float            pitched mode: release fade after note.dur
        "choke": bool                 drum mode: next hit cuts the previous one
     },
     "fallback": <full preset of another engine>}

The sampler engine renders `fallback` whenever the library is missing, has
no matching sample, or raises.
"""

from __future__ import annotations

import numpy as np

# Library drum styles preferred per genre (first = most preferred).
GENRE_SAMPLE_STYLES = {
    "house": ["electronic-909", "electronic", "electronic-808"],
    "techno": ["electronic-909", "electronic"],
    "dnb": ["acoustic", "electronic", "lofi"],
    "hiphop": ["electronic-808", "lofi", "acoustic"],
    "pop": ["electronic", "acoustic", "electronic-808"],
    "band": ["acoustic"],
}


def sampler_preset(query: dict, fallback: dict, rng: np.random.Generator, name: str | None = None, **params) -> dict:
    """Sampler preset for `query` with a synth `fallback` preset.

    Extra keyword `params` override the randomised defaults (e.g. pool=1,
    release_s=0.3, choke=True).
    """
    mode = query.get("mode", "drum")
    p = {
        "query": dict(query),
        "pick": float(rng.random()),
        "kit_pick": float(rng.random()),
        "use_kit": bool(rng.random() < 0.85),
        "pool": int(rng.integers(2, 7)) if mode == "drum" else 1,
        "vel_gamma": float(rng.uniform(1.2, 1.9) if mode == "drum" else rng.uniform(0.6, 1.1)),
        "vel_lp": bool(rng.random() < 0.8),
        "release_s": float(rng.uniform(0.08, 0.4)),
        "choke": bool(fallback.get("params", {}).get("choke", False)),
    }
    p.update(params)
    label = query.get("role") or query.get("family") or "sound"
    return {"engine": "sampler", "name": name or f"sampled {label}", "params": p, "fallback": fallback}
