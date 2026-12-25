"""Pattern switches and drum fills from the rhythm and pitch content of the stems, bar by bar.

Every bar of a stem becomes a vector: onset strength on 16 positions x 3 frequency bands (rhythm) and pitch
classes on 8 positions (pitch, not for drums). Bars are compared by cosine similarity.
* switch   the 8 bars before a bar line repeat among themselves, the 8 bars after it too, but hardly any bar of one
           side is found on the other side (medians, so that single fills do not matter and loops up to 4 bars work).
           Stems that do so are added up by loudness: the result is directly the audible share that changed.
* fill     one bar of the whole drum kit (all drum stems together) is unlike the bars before it, although those
           repeat and the bar after it is like them again; more hits than usual = fill, fewer = hole.
Both need the stem to play on both sides; otherwise it is a join or a drop-out.
"""

from __future__ import annotations

import numpy as np

from gen.multitrack.activity import Grid, Part
from gen.multitrack.stem_features import FPS_C, FPS_S

POS = 16  # rhythm positions per bar
CPOS = 8  # pitch positions per bar
WINDOW = 8  # bars compared on each side of a switch
SAME = 0.60  # least similarity inside a side: there is a repeating pattern at all
CHANGED = 0.15  # least margin inside - across for a stem to count as changed
FILL_BASE = 0.70  # similarity of the bars around a fill
FILL_MARGIN = 0.22


def bar_vectors(flux: np.ndarray, chroma: np.ndarray | None, grid: Grid) -> tuple[np.ndarray, np.ndarray | None]:
    """(T, 3) onset strength and (C, 12) pitch classes -> (bars, POS * 3) rhythm, (bars, CPOS * 12) pitch vectors."""
    flux = flux.astype(np.float32)
    nb = len(grid.bars)
    ends = np.append(grid.bars[1:], grid.bars[-1] + grid.bar_s)
    rhythm = np.zeros((nb, POS, flux.shape[1]), np.float32)
    pitch = np.zeros((nb, CPOS, 12), np.float32) if chroma is not None else None
    for b in range(nb):
        # Position p collects onsets from half a position before to half a position after it.
        edges = grid.bars[b] + (np.arange(POS + 1) - 0.5) / POS * (ends[b] - grid.bars[b])
        k = np.clip(np.round(edges * FPS_S).astype(int), 0, len(flux))
        for p in range(POS):
            if k[p + 1] > k[p]:
                rhythm[b, p] = flux[k[p] : k[p + 1]].max(0)
        if pitch is not None:
            e = np.clip(np.round((grid.bars[b] + np.arange(CPOS + 1) / CPOS * (ends[b] - grid.bars[b])) * FPS_C).astype(int), 0, len(chroma))
            for p in range(CPOS):
                if e[p + 1] > e[p]:
                    pitch[b, p] = chroma[e[p] : e[p + 1]].mean(0)
    # Onsets: one common scale per band, soft floor so that ghost notes neither vanish nor dominate.
    top = np.quantile(rhythm.reshape(-1, rhythm.shape[2]), 0.98, axis=0) + 1e-6
    rhythm = np.minimum(np.maximum(rhythm / top - 0.12, 0), 1.0).reshape(nb, -1)
    if pitch is not None:
        pitch = pitch.reshape(nb, -1)
        pitch /= np.quantile(np.linalg.norm(pitch, axis=1), 0.9) + 1e-9
    return rhythm, pitch


def similarity(v: np.ndarray) -> np.ndarray:
    """(bars, bars) cosine similarity; (nearly) empty bars are like nothing."""
    n = np.linalg.norm(v, axis=1, keepdims=True)
    u = v / np.maximum(n, 1e-9) * (n > 0.02)
    return u @ u.T


def bars_played(part: Part, grid: Grid) -> np.ndarray:
    """(bars,) bool: the stem plays through this bar."""
    play = np.zeros(len(grid.bars), bool)
    for a, z in part.spans:
        play |= (a <= (grid.bars + 0.1 * grid.bar_s) * FPS_S) & (z >= (grid.bars + 0.8 * grid.bar_s) * FPS_S)
    return play


def novelty(sim: np.ndarray, play: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """(bars,) how much the pattern before each bar line differs from the one after it, 0 when either side has none."""
    nb = len(sim)
    out = np.zeros(nb)
    s = sim - 2 * np.eye(nb)  # a bar is not its own repetition
    for b in range(nb):
        old = np.arange(max(b - w, 0), b)[play[max(b - w, 0) : b]]
        new = np.arange(b, min(b + w, nb))[play[b : min(b + w, nb)]]
        if len(old) < w // 2 or len(new) < w // 2:
            continue
        inside = min(np.median(s[np.ix_(old, old)].max(1)), np.median(s[np.ix_(new, new)].max(1)))
        cross = s[np.ix_(old, new)]
        if inside > SAME:
            out[b] = max(inside - max(np.median(cross.max(1)), np.median(cross.max(0))), 0.0)
    return out


def edge(sim: np.ndarray, play: np.ndarray, w: int = 4) -> np.ndarray:
    """(bars,) how well the bar line separates two patterns: the bar after it belongs to what follows and not to
    what came before, the bar before it the other way round. A fill bar belongs to neither."""
    nb = len(sim)
    out = np.zeros(nb)
    for b in range(2, nb - 2):
        old, new = np.arange(max(b - 1 - w, 0), b - 1), np.arange(b + 1, min(b + 1 + w, nb))
        old, new = old[play[old]], new[play[new]]
        if len(old) and len(new) and play[b] and play[b - 1]:
            out[b] = max(sim[b, new].max() - sim[b, old].max(), 0) + max(sim[b - 1, old].max() - sim[b - 1, new].max(), 0)
    return out


def switch_strength(feat: dict, ps: list[Part], grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(stems, bars) change of every stem at each bar line over 8 bars, and how sharply it separates (`edge`)."""
    wide, near = np.zeros((len(ps), len(grid.bars))), np.zeros((len(ps), len(grid.bars)))
    for p in ps:
        if not p.spans:
            continue
        play = bars_played(p, grid)
        drums = str(feat["groups"][p.stem]) == "drums"
        rhythm, pitch = bar_vectors(feat["flux"][p.stem], None if drums else feat["chroma"][p.stem], grid)
        sr = similarity(rhythm)
        wide[p.stem], near[p.stem] = novelty(sr, play), edge(sr, play)
        if pitch is not None:
            # Same rhythm, other notes: only when the rhythm itself carries a pattern on neither side (held chords).
            sp = similarity(pitch)
            wide[p.stem] = np.maximum(wide[p.stem], novelty(sp, play) - 0.1)
            near[p.stem] = np.maximum(near[p.stem], edge(sp, play) - 0.1)
    return wide, near


def kit_deviation(feat: dict, ps: list[Part], grid: Grid) -> list[tuple[int, float, float, bool]]:
    """[(bar, margin, first deviating position 0..1, more hits than usual)] of the whole drum kit."""
    drums = [p for p in ps if str(feat["groups"][p.stem]) == "drums" and p.audible.any()]
    if not drums:
        return []
    # Each drum stem counts by its own loudness; tails and bleed between hits have no onsets anyway.
    lev = np.array([10 ** (0.05 * float(np.quantile(feat["rms"][p.stem], 0.95))) for p in drums])
    flux = sum(feat["flux"][p.stem].astype(np.float32) * (w / lev.max()) ** 0.5 * p.audible[:, None] for p, w in zip(drums, lev))
    play = np.zeros(len(grid.bars), bool)
    for p in drums:
        play |= bars_played(p, grid)
    rhythm, _ = bar_vectors(flux, None, grid)
    sim, amount = similarity(rhythm), rhythm.sum(1)
    out = []
    for b in range(4, len(sim) - 1):
        if not play[b - 4 : b + 2].all():
            continue
        before = [b - 4, b - 3, b - 2, b - 1]
        base = min(np.median([max(sim[i, j] for j in before if j != i) for i in before]), max(sim[b + 1, i] for i in before))
        m = base - max(sim[b, i] for i in before)
        if base >= FILL_BASE and m >= FILL_MARGIN:
            ref = rhythm[before[int(np.argmax(sim[b, before]))]].reshape(POS, -1)
            diff = np.abs(rhythm[b].reshape(POS, -1) - ref).max(1) > 0.35
            out.append((b, float(m), float(np.argmax(diff)) / POS if diff.any() else 0.0, bool(amount[b] >= np.median(amount[before]))))
    return out
