"""Stretches of playing -> "something joins" / "something drops out" events with time and salience.

Time: a join is the first audible moment of the new stem, a drop-out the last moment it still sounds at about its
playing level (the reverb tail after it does not count). Stems that change within `MERGE_BEATS` are one event at the
moment of the loudest of them; its salience is the share of all of them together (salience_audio.py).
Voices that hand over to each other (one singer recorded on many tracks) only count with their net change.
Not events: everything after the music has ended or while the whole song fades out, and changes under
`MIN_SALIENCE`. Slow swells (still rising by `SWELL_DB` over the two bars after the first audible moment) have no
clear moment: they are returned as `unsure`, and the hand-over masks the frames around them.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from gen.multitrack.activity import Grid, Part
from gen.multitrack.salience_audio import Loudness
from gen.multitrack.stem_features import FPS_S
from gen.pattern.common import MIN_SALIENCE

MERGE_BEATS = 2.0
SWELL_DB = 12.0
END_DROP_DB = 8.0
UNSURE_FACTOR = 0.75  # changes between 75 % and 100 % of the smallest salience are neither events nor "nothing"


def playing_matrix(parts: list[Part], n: int) -> np.ndarray:
    """(stems, T) bool: inside a stretch of playing."""
    out = np.zeros((len(parts), n), bool)
    for p in parts:
        for a, b in p.spans:
            out[p.stem, a:b] = True
    return out


def music_end(rms: np.ndarray) -> tuple[int, int]:
    """(frame where the final fade or ending starts, last sounding frame) of the whole song."""
    tot = 10 * np.log10(uniform_filter1d((10 ** (rms.astype(np.float64) / 10)).sum(0), 3 * FPS_S) + 1e-10)
    ref = np.quantile(tot, 0.6)
    loud = np.nonzero(tot > ref - END_DROP_DB)[0]
    sound = np.nonzero(tot > ref - 45)[0]
    return (int(loud[-1]), int(sound[-1])) if len(loud) else (len(tot), len(tot))


def first_moment(rms: np.ndarray, a: int) -> int:
    """Frame where the sound that made the stem audible at frame `a` starts."""
    lo, hi = max(a - 4, 0), min(a + FPS_S // 2, len(rms))
    top = float(rms[lo:hi].max())
    return lo + int(np.argmax(rms[lo:hi] > top - 15))


def last_moment(rms: np.ndarray, a: int, b: int, bar: int) -> int:
    """Last frame of the stretch [a, b) at about its playing level (12 dB below its louder frames)."""
    lo = max(a, b - 3 * bar)
    lev = uniform_filter1d(rms[lo:b].astype(np.float32), 3)
    return lo + int(np.nonzero(lev >= np.quantile(lev, 0.9) - 12)[0][-1]) + 1


def swells(rms: np.ndarray, f: int, bar: int) -> bool:
    """True when the stem keeps getting louder for two bars after it became audible (no clear moment)."""
    head = 10 * np.log10(np.mean(10 ** (rms[f : f + bar // 2].astype(np.float64) / 10)) + 1e-10)
    later = 10 * np.log10(np.mean(10 ** (rms[f + 3 * bar // 2 : f + 5 * bar // 2].astype(np.float64) / 10)) + 1e-10)
    return bool(later - head > SWELL_DB)


def handed_over(starts: list, ends: list, voices: set[int], loud: Loudness, bar: int, width: float) -> tuple[dict, dict]:
    """The singing often moves from one recorded track to the next: that is no drop-out and no join. For the voices
    only what is left over counts: {(frame, stem): 0..1} for starts and ends, 1 when nothing was handed over."""
    a = [(f, s, loud.weights(f, f + bar)[s]) for f, s in starts if s in voices]
    b = [(f, s, loud.weights(f - bar, f)[s]) for f, s in ends if s in voices]

    def rest(mine: list, other: list) -> dict:
        """Net share of each moment against the opposite changes around it."""
        out = {}
        for f, s, _ in mine:
            same, back = sum(w for g, _, w in mine if abs(g - f) <= width), sum(w for g, _, w in other if abs(g - f) <= width)
            out[f, s] = max(0.0, 1 - back / max(same, 1e-9))
        return out

    return rest(a, b), rest(b, a)


def join_leave(feat: dict, parts: list[Part], grid: Grid) -> dict:
    """All joins and drop-outs: {"enter": [...], "leave": [...], "unsure": [[t0, t1, type], ...]}."""
    rms, n = feat["rms"].astype(np.float32), feat["rms"].shape[1]
    bar = int(round(grid.bar_s * FPS_S))
    loud = Loudness(feat["rms"], feat["peak"], playing_matrix(parts, n), grid.bar_s)
    fade_from, _ = music_end(rms)
    starts, ends, unsure = [], [], []
    for p in parts:
        for a, b in p.spans:
            f = first_moment(rms[p.stem], a)
            if p.heard[a : a + 3 * bar // 2].any():  # else it slips in behind louder parts
                (unsure if swells(rms[p.stem], f, bar) else starts).append((f, p.stem))
            g = last_moment(rms[p.stem], a, b, bar)
            if g < fade_from - 3 * bar // 2 and p.heard[max(g - 3 * bar // 2, 0) : g].any():  # after that the song itself ends
                ends.append((g, p.stem))
    out: dict = {"enter": [], "leave": [], "unsure": [[f / FPS_S - 0.5, (f + 2 * bar) / FPS_S, "enter"] for f, _ in unsure]}
    # From the final fade on nobody can say which silence is a drop-out and which is the end of the song.
    out["unsure"].append([(fade_from - 3 * bar // 2) / FPS_S, n / FPS_S, "leave"])
    width = MERGE_BEATS * grid.beat_s * FPS_S
    voices = {p.stem for p in parts if str(feat["groups"][p.stem]) == "vocals"}
    net = dict(zip(("enter", "leave"), handed_over(starts, ends, voices, loud, bar, width)))
    for name, moments in (("enter", starts), ("leave", ends)):
        for m in moments:
            if net[name].get(m, 1.0) < 1:
                out["unsure"].append([m[0] / FPS_S - 0.3, m[0] / FPS_S + grid.bar_s, name])
        moments = [m for m in moments if net[name].get(m, 1.0) > 0]
        for group in clusters(sorted(moments), width):
            stems = {s: net[name].get((f, s), 1.0) for f, s in group}
            w = [loud.weights(f, f + bar)[s] if name == "enter" else loud.weights(f - bar, f)[s] for f, s in group]
            f = group[int(np.argmax(w))][0]
            # measured around the whole cluster, so that a pick-up and the bar line count together
            sal = loud.share(stems, max(g[0] for g in group) if name == "enter" else min(g[0] for g in group), name == "enter")
            t = f / FPS_S
            if sal >= MIN_SALIENCE:
                out[name].append({"t": round(t, 3), "sal": round(sal, 3), "stems": [str(feat["ids"][s]) for s in sorted(stems)]})
            elif sal >= UNSURE_FACTOR * MIN_SALIENCE:
                out["unsure"].append([t - 0.3, t + grid.bar_s, name])
    return out


def clusters(moments: list[tuple[int, int]], width: float) -> list[list[tuple[int, int]]]:
    """Groups sorted (frame, stem) moments that lie within `width` frames of the first of the group."""
    out: list[list[tuple[int, int]]] = []
    for m in moments:
        if out and m[0] - out[-1][0][0] <= width:
            out[-1].append(m)
        else:
            out.append([m])
    return out
