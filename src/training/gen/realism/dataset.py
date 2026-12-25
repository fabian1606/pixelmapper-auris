"""Turns extraction results into comparable sample sets and feature matrices.

A `Side` is one sample of tracks (e.g. "generated, tracked grid, house" or
"FMA split a, house"). `matrix` builds a track x column matrix from a list of
feature keys (histograms expand to one column per bin) and `feature_space`
decides which keys two sides share.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from gen.realism.sources import TrackRef

# ── Rows and sides ───────────────────────────────────────────────────────────


@dataclass
class Row:
    """One track in one variant."""

    key: str
    source: str
    genres: tuple[str, ...]
    group: str
    split: str | None
    variant: str
    feats: dict
    segments: list[dict]
    patch: np.ndarray | None


@dataclass
class Side:
    """A named sample of rows."""

    name: str
    rows: list[Row] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def genre(self, g: str) -> "Side":
        """Rows that count for genre g."""
        return Side(f"{self.name}/{g}", [r for r in self.rows if g in r.genres])


def build_rows(refs: list[TrackRef], results: dict[str, dict]) -> list[Row]:
    """Flattens extraction results into rows (one per available variant)."""
    out = []
    for ref in refs:
        res = results.get(ref.key)
        if not res or "error" in res:
            continue
        for v, e in res["variants"].items():
            if not e["track"]:
                continue
            out.append(Row(ref.key, ref.source, ref.genres(), ref.group, ref.split, v, e["track"], e["segments"], e["patch"]))
    return out


def select(rows: list[Row], name: str, source_prefix: str, variant: str, split: str | None = None) -> Side:
    """Rows of a source (prefix match) in one variant (optionally one split)."""
    return Side(name, [r for r in rows if r.source.startswith(source_prefix) and r.variant == variant
                       and (split is None or r.split == split)])


def half_split(side: Side, salt: str = "half") -> tuple[Side, Side]:
    """Deterministic split of a side into two halves by group (artist) hash."""
    a, b = Side(side.name + ":a"), Side(side.name + ":b")
    for r in side.rows:
        h = int(hashlib.md5((salt + r.group).encode()).hexdigest()[:8], 16)
        (a if h % 2 == 0 else b).rows.append(r)
    return a, b


# ── Feature space ────────────────────────────────────────────────────────────


def kind(value) -> str:
    """'hist' for arrays, 'scalar' otherwise."""
    return "hist" if isinstance(value, np.ndarray) else "scalar"


def feature_space(sides: list[Side], prefixes: tuple[str, ...] = ("m.", "a."), min_cover: float = 0.6,
                  segments: bool = False) -> dict[str, tuple[str, int]]:
    """Keys present in >= min_cover of the tracks of EVERY side -> (kind, length)."""
    common: dict[str, tuple[str, int]] | None = None
    for s in sides:
        items = [seg for r in s.rows for seg in r.segments] if segments else [r.feats for r in s.rows]
        if not items:
            return {}
        cnt: dict[str, int] = {}
        meta: dict[str, tuple[str, int]] = {}
        for f in items:
            for k, v in f.items():
                if k.startswith(prefixes):
                    cnt[k] = cnt.get(k, 0) + 1
                    meta[k] = (kind(v), len(v) if isinstance(v, np.ndarray) else 1)
        keys = {k: meta[k] for k, c in cnt.items() if c >= min_cover * len(items)}
        common = keys if common is None else {k: v for k, v in common.items() if k in keys and keys[k] == v}
    return dict(sorted((common or {}).items()))


def matrix(items: list[dict], space: dict[str, tuple[str, int]]) -> tuple[np.ndarray, list[str], list[str]]:
    """Feature dicts -> (n, d) matrix with NaN for missing values, column names
    ("key" or "key[i]") and the column's feature key (for grouped importance)."""
    cols, owners = [], []
    for k, (kd, n) in space.items():
        if kd == "hist":
            cols += [f"{k}[{i}]" for i in range(n)]
            owners += [k] * n
        else:
            cols.append(k)
            owners.append(k)
    X = np.full((len(items), len(cols)), np.nan)
    for i, f in enumerate(items):
        j = 0
        for k, (kd, n) in space.items():
            v = f.get(k)
            if v is not None:
                X[i, j : j + n] = v
            j += n
    return X, cols, owners


def values(side: Side, key: str) -> list:
    """All values of one feature key on a side (missing skipped)."""
    return [r.feats[key] for r in side.rows if key in r.feats]
