"""Drum fills from the drum stems: a stretch of a bar that differs from the same stretch of the bars around it.

The kit's onsets are laid on 16 positions x 3 bands per bar. Every position is compared with its median over the up to
`SIDE` bars before and after (without the bar itself), so slow changes, pattern switches and hand-played unevenness do not
matter: only what stands out against BOTH sides counts. A quarter bar is deviating when its difference is large against the
usual unevenness of this song. Deviating quarters are joined; the time is the first position that really differs.
"""

from __future__ import annotations

import numpy as np

from gen.multitrack.activity import Grid, Part
from gen.multitrack.patterns import POS, bar_vectors, bars_played
from gen.multitrack.stem_features import FPS_S

SIDE = 4  # bars compared on each side
BANDS = np.array([1.0, 1.0, 0.6])  # kick, snare / toms, cymbals
FILL = 3.2  # least deviation of a quarter bar, in units of the song's usual unevenness
LEAST = 0.55  # ... and absolute (one clear extra or missing hit = 1)
MIN_BARS = 5  # the kit plays at least so many of the bars around


def kit_flux(feat: dict, ps: list[Part]) -> tuple[np.ndarray, list[Part]] | None:
    """Onset strength of all drum stems together, every stem by its own loudness."""
    drums = [p for p in ps if str(feat["groups"][p.stem]) == "drums" and p.audible.any()]
    if not drums:
        return None
    lev = np.array([10 ** (0.05 * float(np.quantile(feat["rms"][p.stem], 0.95))) for p in drums])
    return sum(feat["flux"][p.stem].astype(np.float32) * (w / lev.max()) ** 0.5 * p.audible[:, None] for p, w in zip(drums, lev)), drums


def deviation_map(rhythm: np.ndarray, play: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bars, POS) signed difference from the surrounding bars, its size, and which bars can be judged."""
    nb = len(rhythm)
    x = rhythm.reshape(nb, POS, -1)
    size, sign, ok = np.zeros((nb, POS)), np.zeros((nb, POS)), np.zeros(nb, bool)
    for b in range(nb):
        near = [i for i in range(max(b - SIDE, 0), min(b + SIDE + 1, nb)) if i != b and play[i]]
        before, after = [i for i in near if i < b], [i for i in near if i > b]
        if len(near) < MIN_BARS or not before:
            continue
        ok[b] = True
        # Against each side alone as well: the first bar of a new pattern equals what follows and is no fill.
        refs = [np.median(x[s], axis=0) for s in (near, before, after) if len(s) >= 2]
        d = np.stack([(x[b] - r) * BANDS for r in refs])
        k = np.abs(d).sum((1, 2)).argmin()
        size[b], sign[b] = np.abs(d[k]).max(1), d[k].sum(1)
    return sign, size, ok


def fills(feat: dict, ps: list[Part], grid: Grid, fill: float = FILL, least: float = LEAST) -> list[dict]:
    """[{"t", "end", "strength", "more"}]; strength = deviation of the strongest quarter bar (1 = one clear hit)."""
    kit = kit_flux(feat, ps)
    if kit is None:
        return []
    flux, drums = kit
    play = np.zeros(len(grid.bars), bool)
    for p in drums:
        play |= bars_played(p, grid)
    rhythm, _ = bar_vectors(flux, None, grid)
    sign, size, ok = deviation_map(rhythm, play)
    q = size.reshape(len(size), 4, POS // 4).sum(2)  # per quarter bar
    usual = np.median(q[ok]) + 0.05 if ok.any() else 1.0
    out: list[dict] = []
    for b in np.nonzero(ok)[0]:
        hit = np.nonzero((q[b] >= fill * usual) & (q[b] >= least))[0]
        if not len(hit):
            continue
        first = hit[0] * (POS // 4)
        strong = np.nonzero(size[b, first:] > 0.35)[0]
        pos = first + (int(strong[0]) if len(strong) else 0)
        t = float(grid.bars[b] + pos / POS * grid.bar_s)
        s = float(q[b].max())
        if out and t - out[-1]["t"] < 0.9 * grid.bar_s:  # one fill across a bar line
            out[-1]["strength"] = max(out[-1]["strength"], s)
            continue
        out.append({"t": t, "bar": int(b), "strength": s, "rel": s / usual, "more": bool(sign[b].sum() > 0)})
    return out


def onset_near(flux: np.ndarray, t: float, reach: float = 0.06) -> float:
    """Snaps a time to the strongest onset close to it."""
    a, z = max(int((t - reach) * FPS_S), 0), int((t + reach) * FPS_S) + 1
    return (a + int(flux[a:z].sum(1).argmax())) / FPS_S if z <= len(flux) and flux[a:z].any() else t
