"""Joins, drop-outs, pattern switches and fills from the notes of every instrument (real recordings with aligned MIDI: rwc.py).

Input: layers of (onset, end, pitch, loudness) and the bar lines. Every bar of a layer becomes a rhythm (onsets on 16 places); two bars
are alike when their onsets agree (Dice, one place of tolerance counts half). Then, per layer:
    join / drop-out   a stretch of playing begins / ends; pauses up to `GAP` bars are breathing, stretches under `LEAST` bars one-offs
    switch            the two bars before are one pattern, this bar and the next another one
    fill              the bar is unlike the bars around it, which are alike; time = first onset that differs
Layers that change in the same bar are one event; its size is their share of the loudness, with the factors of salience.py.
Checked against the exact labels of generated tracks (`python note_rules.py`): only types that pass are used for training.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from dataclasses import dataclass

import numpy as np

PLACES = 16
GAP, GAP_VOICE, LEAST = 1, 2, 2  # bars
ALIKE, UNLIKE = 0.72, 0.62  # likeness of two bars
SMALLEST = 0.08  # size of an event


@dataclass
class Voice:
    """One instrument (or one drum)."""

    name: str
    drum: bool
    weight: float  # loudness proxy
    notes: np.ndarray  # (n, 4): onset, end, pitch, velocity
    voice: bool = False  # sings: pauses are longer


def rhythms(v: Voice, bars: np.ndarray) -> tuple[np.ndarray, list[list[float]], np.ndarray]:
    """(bars, PLACES) onsets 0/1, onset times per bar, (bars,) sounding."""
    nb = len(bars) - 1
    grid, times, on = np.zeros((nb, PLACES)), [[] for _ in range(nb)], np.zeros(nb, bool)
    for a, z, *_ in v.notes:
        b = int(np.searchsorted(bars, a + 0.03, side="right")) - 1
        if 0 <= b < nb:
            grid[b, min(int(round((a - bars[b]) / (bars[b + 1] - bars[b]) * PLACES)), PLACES - 1)] = 1
            times[b].append(float(a))
            on[b] = True
            e = int(np.searchsorted(bars, z - 0.25 * (bars[b + 1] - bars[b]), side="right")) - 1
            on[b : min(e, nb - 1) + 1] = True  # held notes sound on
    return grid, times, on


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """Likeness of two rhythms, 0..1 (two empty bars: 1)."""
    n = a.sum() + b.sum()
    if not n:
        return 1.0
    same = np.minimum(a, b)
    ra, rb = a - same, b - same
    near = min((ra * np.maximum(np.roll(rb, 1), np.roll(rb, -1))).sum(), rb.sum())
    return float((2 * same.sum() + near) / n)


def stretches(on: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """[first bar, end bar) of playing."""
    out: list[list[int]] = []
    for b in np.nonzero(on)[0]:
        if out and b - out[-1][1] <= gap:
            out[-1][1] = int(b) + 1
        else:
            out.append([int(b), int(b) + 1])
    return [(a, z) for a, z in out if z - a >= LEAST]


def first_unlike(times: list[float], other: list[float], here: tuple[float, float], there: tuple[float, float]) -> float | None:
    """Time in this bar of the first onset that the other bar does not have, or of the first one that stays away."""
    x = [(t - here[0]) / (here[1] - here[0]) for t in times]
    y = [(t - there[0]) / (there[1] - there[0]) for t in other]
    d = [q for q in y if not any(abs(q - p) < 0.045 for p in x)] + [p for p in x if not any(abs(q - p) < 0.045 for q in y)]
    return here[0] + min(max(min(d), 0.0), 1.0) * (here[1] - here[0]) if d else None


def events(voices: list[Voice], bars: np.ndarray) -> dict[str, list[tuple[float, float]]]:
    """{"enter" | "leave" | "switch" | "deviation": [(t, size)]}; bars = bar lines including the end of the last bar."""
    nb = len(bars) - 1
    total, found = np.zeros(nb), {k: {} for k in ("enter", "leave", "switch", "deviation")}
    data = []
    for v in voices:
        grid, times, on = rhythms(v, bars)
        spans = stretches(on, GAP_VOICE if v.voice else GAP)
        for a, z in spans:
            total[a:z] += v.weight
        data.append((v, grid, times, on, spans))
    if not total.any():
        return {k: [] for k in found}
    floor = 0.35 * np.quantile(total[total > 0], 0.9)
    music = np.nonzero(total)[0]

    def add(kind: str, bar: int, t: float, w: float) -> None:
        found[kind].setdefault(bar, []).append((t, w))

    for v, grid, times, on, spans in data:
        for a, z in spans:
            if a > music[0]:
                first = next((times[b][0] for b in range(a, z) if times[b]), bars[a])
                add("enter", a, first, v.weight)
            if z <= music[-1]:
                ends = v.notes[(v.notes[:, 0] < bars[z] - 0.02), 1]
                add("leave", z, float(min(max(ends.max(), bars[z - 1]), bars[z] + 0.1)) if len(ends) else float(bars[z]), v.weight)
            for b in range(a, z):
                s = lambda i, j: alike(grid[i], grid[j]) if a <= j < z else -1.0  # noqa: E731
                if grid[b].sum() == 0 and not on[b]:
                    pass
                near = [i for i in (b - 4, b - 2, b - 1, b + 1, b + 2, b + 4) if a <= i < z]
                if b - 2 >= a and b + 1 < z and b - 1 >= a:
                    # A loop may be one or two bars long.
                    old = max(s(b - 1, b - 2), min(s(b - 1, b - 3), s(b - 2, b - 4)))
                    new = max(s(b, b + 1), min(s(b, b + 2), s(b + 1, b + 3)))
                    cross = max(alike(grid[i], grid[j]) for i in (b, b + 1) for j in range(max(a, b - 4), b))
                    if old >= ALIKE and new >= ALIKE and cross < UNLIKE:
                        add("switch", b, float(bars[b]), v.weight)
                        continue
                if b > a and len(near) >= 2:
                    like = max(s(b, i) for i in near)
                    others = [alike(grid[i], grid[j]) for i in near for j in near if i < j]
                    if like < UNLIKE + 0.13 and others and np.quantile(others, 0.5) >= ALIKE:
                        i = max(near, key=lambda q: s(b, q))
                        t = first_unlike(times[b], times[i], (bars[b], bars[b + 1]), (bars[i], bars[i + 1]))
                        if t is not None:
                            more = grid[b].sum() > grid[i].sum() + 1
                            add("deviation", b, t, v.weight * (1.0 if more and v.drum else 0.6) * min(1.0, 1.6 * (1 - like)))
        # Drums that only play in fills (toms, crashes are too short for a stretch): part of the fill of that bar.
        if v.drum:
            for b in np.nonzero(on)[0]:
                if not any(a <= b < z for a, z in spans) and len(times[b]) >= 3 and total[b]:
                    add("deviation", int(b), times[b][0], v.weight)
    out: dict[str, list[tuple[float, float]]] = {}
    for kind, per in found.items():
        out[kind] = []
        for b, xs in sorted(per.items()):
            around = max(total[min(b, nb - 1)], total[b - 1] if b else 0, floor)
            size = min(1.0, sum(w for _, w in xs) / around)
            if size >= SMALLEST:
                loud = max(w for _, w in xs)
                out[kind].append((min(t for t, w in xs if w >= 0.5 * loud), size))
    return out


# ── Check against generated tracks ───────────────────────────────────────────


def _check() -> None:
    """Found / right / time error of every type on generated test tracks (their notes are the input, their labels the answer)."""
    import json

    from gen.pattern.common import EVENTS, FPS, GEN_MEL_CACHE, GEN_TRACKS
    from gen.pattern.listener_errors import match
    from gen.pattern.pattern_data import load_gen_track
    from gen.pattern.salience import ROLE_WEIGHT

    names = json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"]
    names = [n for n in names if (GEN_TRACKS / n / "labels.json").exists()]
    tot = {(k, s): np.zeros(4) for k in ("enter", "leave", "switch", "deviation") for s in (0.08, 0.2)}
    off = {k: [] for k in ("enter", "leave", "switch", "deviation")}
    for n in names:
        lab = json.loads((GEN_TRACKS / n / "labels.json").read_text())
        bars = np.array([b["t"] for b in lab["bars"]] + [lab["bars"][-1]["t_end"]])
        voices = []
        for la in lab["layers"]:
            o = la["onsets"]
            if la["group"] == "fx" or not o["t"]:
                continue
            x = np.array([o["t"], np.array(o["t"]) + np.array(o["dur"]), o["pitch"], o["vel"]]).T
            voices.append(Voice(la["id"], la["group"] == "drums", ROLE_WEIGHT.get(la["role"], 0.5) * float(np.mean(o["vel"])) / 0.7, x, la["role"] == "vocal"))
        est, imp = events(voices, bars), load_gen_track(n).imp
        for (k, s), c in tot.items():
            row = imp[EVENTS.index(k)] / 255
            ref = np.nonzero(row >= (s if s > 0.1 else (0.18 if k == "deviation" else 0.08)))[0] / FPS
            every = np.nonzero(row)[0] / FPS
            e = np.array([t for t, z in est[k] if z >= s])
            a, _ = match(ref, np.array([t for t, _ in est[k]]))
            _, b = match(every, e)
            c += [a.sum(), len(ref), b.sum(), len(e)]
            if s < 0.1 and len(ref) and len(e):
                d = e[np.abs(np.subtract.outer(ref, e)).argmin(1)] - ref
                off[k] += list(d[np.abs(d) < 1])
    for (k, s), c in tot.items():
        print(f"{k:10s} size >= {s}: found {c[0] / c[1]:.0%} of {c[1]:.0f}, right {c[2] / max(c[3], 1):.0%} of {c[3]:.0f}" + (f", time error median {np.median(off[k]):+.2f} s, within 0.15 s {np.mean(np.abs(off[k]) < 0.15):.0%}" if s < 0.1 else ""))


if __name__ == "__main__":
    _check()
