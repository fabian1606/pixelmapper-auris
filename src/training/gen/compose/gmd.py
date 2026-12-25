"""Groove MIDI Dataset (GMD, Magenta, CC BY 4.0) access for the composer.

Reads the files written by `gmd_extract.py` into data/gen/gmd/:
  grooves.json           4/4 performed loops (4-bar / 2-bar "beat" chunks and
                         1-bar "fill" bars) quantised to a grid with the human
                         offsets kept: hits = [[tatum, role, offset_beats, vel]]
  grooves_other_ts.json  the same for 3/4, 6/8, ...
  stats.json             micro-timing / velocity statistics per style, tempo
                         bucket, role and 16th position (see SOURCE.md there)

Everything is loaded lazily once per process and cached. When the files are
missing (fresh checkout without the data), `available()` is False and the
composer falls back to the written patterns + statistical humanisation with
built-in defaults.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

import numpy as np

# data/gen/gmd relative to this file (src/training/gen/compose).
GMD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                                       "data", "gen", "gmd"))

# GMD styles used per composer drum style (weights = preference).
STYLE_MAP = {
    "band": {"rock": 8, "pop": 2, "punk": 1.5, "soul": 1, "funk": 1, "country": 1, "blues": 0.7},
    "pop": {"pop": 3, "rock": 3, "soul": 2, "funk": 2, "dance": 1, "reggae": 0.5},
    "boombap": {"hiphop": 5, "funk": 2, "soul": 2, "neworleans": 0.5},
}

# Built-in fallback humanisation when stats.json is missing: per-hit jitter (ms).
DEFAULT_JITTER_MS = {"kick": 12.0, "snare": 12.0, "hat_closed": 11.0, "hat_open": 11.0, "ride": 10.0}


def available() -> bool:
    """True when the extracted GMD files exist."""
    return os.path.exists(os.path.join(GMD_DIR, "grooves.json"))


@lru_cache(maxsize=1)
def _grooves() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(4/4 grooves, other-meter grooves), sorted by id for determinism."""
    out = []
    for name in ("grooves.json", "grooves_other_ts.json"):
        path = os.path.join(GMD_DIR, name)
        if os.path.exists(path):
            with open(path) as fh:
                data = json.load(fh)
            out.append(sorted(data, key=lambda g: g["id"]))
        else:
            out.append([])
    return out[0], out[1]


@lru_cache(maxsize=1)
def stats() -> dict[str, Any]:
    """stats.json content ({} when missing)."""
    path = os.path.join(GMD_DIR, "stats.json")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


_BACKBEAT: dict[str, bool] = {}  # cache: groove id -> backbeat_ok
_KEEPER: dict[str, str | None] = {}  # cache: groove id -> time-keeping cymbal


def _keeper(g: dict[str, Any]) -> str | None:
    """Cymbal with the most hits (hats / ride / crash), cached per groove."""
    if g["id"] not in _KEEPER:
        cnt: dict[str, int] = {}
        for h in g["hits"]:
            if h[1] in ("hat_closed", "hat_open", "ride", "crash"):
                cnt[h[1]] = cnt.get(h[1], 0) + 1
        _KEEPER[g["id"]] = max(cnt, key=cnt.get) if cnt else None
    return _KEEPER[g["id"]]


def backbeat_ok(g: dict[str, Any]) -> bool:
    """Cached `_backbeat_ok`."""
    if g["id"] not in _BACKBEAT:
        _BACKBEAT[g["id"]] = _backbeat_ok(g)
    return _BACKBEAT[g["id"]]


def _backbeat_ok(g: dict[str, Any]) -> bool:
    """True for 4/4 beat loops with a clear backbeat (snare on 2 and 4, or on 3 for half time)
    in >= 75 % of the bars and a kick on the downbeat in >= 50 % of the bars.

    Filters loops whose bar phase is ambiguous (pickups, displaced patterns) and
    fill-like / free-time chunks, so the label grid of a live kit stays right.
    """
    tpb = g["grid"]
    per_bar = 4 * tpb
    snare = [set() for _ in range(g["n_bars"])]
    kick = [False] * g["n_bars"]
    for tat, role, _, vel in g["hits"]:
        b, k = divmod(int(tat), per_bar)
        if b >= g["n_bars"]:
            continue
        if role == "snare" and vel >= 0.35:
            snare[b].add(k)
        if role == "kick" and k == 0:
            kick[b] = True
    back = sum(1 for s in snare if {tpb, 3 * tpb} <= s) / g["n_bars"]
    half = sum(1 for s in snare if 2 * tpb in s and tpb not in s) / g["n_bars"]
    return max(back, half) >= 0.75 and sum(kick) / g["n_bars"] >= 0.5


def pick_groove(rng: np.random.Generator, drum_style: str, bpm: float, ts: tuple[int, int],
                kind: str = "beat", exclude: set[str] | None = None, need_roles: tuple[str, ...] = ("kick", "snare"),
                grid: int | None = 4, prefer: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """A performed groove close in tempo to `bpm` (quarter-note BPM).

    Candidates come from the styles mapped to `drum_style`; the chance of a
    groove falls off with its tempo distance (Gaussian, sd 12 % of bpm), so
    timing offsets measured in beats stay plausible after re-timing.
    """
    four, other = _grooves()
    pool = four if tuple(ts) == (4, 4) else [g for g in other if tuple(g["ts"]) == tuple(ts)]
    styles = STYLE_MAP.get(drum_style, {"rock": 1})
    if tuple(ts) != (4, 4):
        styles = None  # few files: accept every style
    cands, weights = [], []
    for g in pool:
        if g["kind"] != kind or (exclude and g["id"] in exclude):
            continue
        if grid is not None and g["grid"] != grid:
            continue
        if styles is not None and g["style"] not in styles:
            continue
        roles = g.get("_roles")
        if roles is None:
            roles = g["_roles"] = {h[1] for h in g["hits"]}
        if kind == "beat" and not all(r in roles for r in need_roles):
            continue
        if kind == "beat" and tuple(ts) == (4, 4) and not backbeat_ok(g):
            continue
        sw = 1.0 if styles is None else styles[g["style"]]
        if prefer:  # time-keeping cymbal (most hits among hats / ride / crash) in `prefer` -> x8, else x0.25
            keeper = _keeper(g)
            sw *= 8.0 if keeper in prefer else 0.25
        d = (g["bpm"] - bpm) / (0.08 * bpm)
        cands.append(g)
        weights.append(sw * np.exp(-0.5 * d * d) + 1e-6)
    if not cands:
        return None
    w = np.asarray(weights)
    return cands[int(rng.choice(len(cands), p=w / w.sum()))]


def cell(style: str, bpm: float, role: str, pos16: int) -> list[float] | None:
    """[n, mean_ms, mean_beats, std_ms, mean_vel, std_vel] for a metrical cell."""
    st = stats().get("cells", {})
    bucket = "<90" if bpm < 90 else "90-120" if bpm <= 120 else ">120"
    for s, b in ((style, bucket), (style, "all"), ("all", bucket), ("all", "all")):
        c = st.get(s, {}).get(b, {}).get(role, {}).get(str(pos16))
        if c:
            return c
    return None


def drift_params(style: str) -> tuple[float, float, float]:
    """(per-bar ensemble drift sd ms, bar-to-bar correlation, per-hit jitter sd ms)."""
    d = stats().get("drift", {}).get(style) or stats().get("drift", {}).get("all")
    if not d:
        return 10.0, 0.2, 14.0
    return float(d["bar_std_ms"]), float(d["bar_lag1"]), float(d["hit_std_ms"])
