"""All labels of one song from its stem features and its bar grid."""

from __future__ import annotations

import numpy as np

from gen.multitrack.activity import Grid, Part, parts
from gen.multitrack.joins import join_leave, playing_matrix
from gen.multitrack.patterns import CHANGED, kit_deviation, switch_strength
from gen.multitrack.salience_audio import Loudness
from gen.multitrack.stem_features import FPS_S
from gen.pattern.common import MIN_SALIENCE

SWITCH_SURE = 0.25  # audible share that changes its pattern: from here on it is an event ...
SWITCH_MAYBE = 0.08  # ... and between the two values nobody knows (masked, not "nothing happened")
NEIGHBOUR = 3  # bars around a switch without a second one


def switch_events(feat: dict, ps: list[Part], grid: Grid, loud: Loudness) -> tuple[list[dict], list[list]]:
    """Bar lines where the sounding patterns are replaced by other ones, and the doubtful stretches."""
    wide, sharp = switch_strength(feat, ps, grid)
    w = np.stack([loud.weights(int(t * FPS_S), int(t * FPS_S) + loud.bar) for t in grid.bars], axis=1)
    full = np.maximum(np.maximum(w.sum(0), np.append(0, w.sum(0)[:-1])), loud.floor)
    share = (w * (wide > CHANGED)).sum(0) / full
    local = (w * sharp).sum(0) / full  # peaks at the exact bar line, `share` is a plateau around it
    rank = share + 1e-3 * local
    events, doubt, taken = [], [], np.zeros(len(share), bool)
    for b in np.argsort(-rank):
        if share[b] < SWITCH_MAYBE:
            break
        if taken[b]:
            continue
        lo, hi = max(b - 2, 0), min(b + 3, len(share))
        near = np.where(share[lo:hi] > 0.6 * share[b], local[lo:hi], -1)
        c = lo + int(np.nonzero(near >= 0.85 * near.max())[0][-1])  # nearly equal: the later one, a fill belongs to the old part
        taken[max(c - NEIGHBOUR, 0) : c + NEIGHBOUR + 1] = True
        if share[b] >= SWITCH_SURE:
            stems = np.nonzero(wide[:, b] > CHANGED)[0]
            events.append({"t": round(float(grid.bars[c]), 3), "sal": round(float(min(share[b], 1)), 3), "stems": [str(feat["ids"][s]) for s in stems]})
        else:
            doubt.append([float(grid.bars[c]) - grid.bar_s, float(grid.bars[c]) + 2 * grid.bar_s, "switch"])
    return sorted(events, key=lambda e: e["t"]), doubt


def fill_events(feat: dict, ps: list[Part], grid: Grid, loud: Loudness, switched: list[dict]) -> list[dict]:
    """One-bar departures of the drum kit from its pattern. Salience = share of the drums in that bar."""
    out = []
    drums = [p.stem for p in ps if str(feat["groups"][p.stem]) == "drums"]
    for b, margin, pos, more in kit_deviation(feat, ps, grid):
        f = int(grid.bars[b] * FPS_S)
        before, now = loud.weights(f - loud.bar, f), loud.weights(f, f + loud.bar)
        sal = min(1.0, max(before[drums].sum(), now[drums].sum()) / max(before.sum(), now.sum(), loud.floor))
        t = float(grid.bars[b] + pos * grid.bar_s)
        if sal >= MIN_SALIENCE and all(abs(e["t"] - grid.bars[b]) > 0.5 * grid.bar_s for e in switched):
            out.append({"t": round(t, 3), "sal": round(float(sal), 3), "margin": round(margin, 2), "kind": "fill" if more else "hole", "stems": ["drums"]})
    return out


def label_song(feat: dict, grid: Grid) -> dict:
    """{"enter", "leave", "switch", "deviation": [{"t", "sal", "stems"}], "unsure": [[t0, t1, type]]}."""
    p = parts(feat, grid)
    out = join_leave(feat, p, grid)
    out["switch"], out["deviation"] = [], []
    if grid.tracked:
        loud = Loudness(feat["rms"], feat["peak"], playing_matrix(p, feat["rms"].shape[1]), grid.bar_s)
        out["switch"], doubt = switch_events(feat, p, grid, loud)
        out["unsure"] += doubt
        out["deviation"] = fill_events(feat, p, grid, loud, out["switch"])
    out["gap_bars"] = {str(feat["ids"][x.stem]): round(x.gap_bars, 2) for x in p}
    return out
