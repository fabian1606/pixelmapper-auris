"""Beats and bars from the beat / downbeat curves, assuming that music keeps its tempo and its bar.

A bar-pointer model (Whiteley et al. 2006; Krebs et al. 2015) run forwards only: every combination of tempo, beat of the bar and
position inside the beat has a probability that moves on with time. The tempo may only drift a little at a beat, and each new model
value raises the positions it agrees with. So a peak where a beat is due counts a lot, one in between hardly at all, and missing
beats are carried on. Nothing is trained; the constants were chosen on 30 Harmonix validation songs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUB = 4  # steps per frame
MIN_BPM, MAX_BPM = 68, 190
STEADY = 200  # how strongly the tempo is held
NARROW = 8  # one beat / NARROW is where a beat peak is expected
THREE = 0.06  # prior weight of bars of three
FLOOR = 0.03  # how little a single value can prove
HOLD = 1000  # the count only jumps to a position this many times more likely than carrying on


@dataclass
class Beat:
    """A beat: seconds, position in the bar (1 = the one), number of the bar, beats per bar."""

    time: float
    in_bar: int
    bar: int
    meter: int


class _Group:
    """All positions of one meter: cells[tempo, beat, place in a ring of n steps]."""

    def __init__(self, meter: int, n: np.ndarray) -> None:
        self.meter, self.n, size = meter, n, int(n.max())
        self.rows = np.arange(len(n))
        self.cells = np.zeros((len(n), meter, size))
        weight = THREE if meter == 3 else 1
        for i, k in enumerate(n):
            self.cells[i, :, :k] = weight / (len(n) * k * meter)
        self.head = np.zeros(len(n), int)
        way = np.exp(-STEADY * np.abs(n[None] / n[:, None] - 1))  # from tempo i to tempo j
        way /= way.sum(1, keepdims=True)
        self.way = np.where(way > 1e-5, way, 0).T
        edge = np.maximum(1, np.floor(n / NARROW + 0.5).astype(int))
        self.lane, self.place = np.nonzero(np.arange(edge.max())[None] < edge[:, None])

    def advance(self, one: float, other: float) -> None:
        """One step on: tempi mix at the beat borders, positions near a beat are weighed with the evidence."""
        self.head = (self.head + self.n - 1) % self.n
        leaving = self.cells[self.rows, :, self.head]
        self.cells[self.rows, :, self.head] = self.way @ np.roll(leaving, 1, axis=1)
        gain = np.full(self.meter, other)
        gain[0] = one
        self.cells[self.lane, :, (self.head[self.lane] + self.place) % self.n[self.lane]] *= gain


class BarTracker:
    """Feed one frame at a time with `push`; the result never changes when more audio arrives."""

    def __init__(self, fps: float) -> None:
        self.rate = fps * SUB
        n = np.arange(int(60 * self.rate / MAX_BPM + 0.5), int(60 * self.rate / MIN_BPM + 0.5) + 1)
        self.groups = [_Group(4, n), _Group(3, n)]
        self.before = (0.0, 0.0)
        self.step, self.last, self.bar, self.last_in_bar = 0, -1e9, 0, 0
        self.at: tuple[float, int, _Group] | None = None  # beats since the one, steps per beat, meter

    def push(self, beat: float, down: float) -> Beat | None:
        """Beat and downbeat probability of one frame -> the beat that starts in it, if any."""
        b0, d0 = self.before
        for k in range(1, SUB + 1):
            b, d = b0 + (beat - b0) * k / SUB, min(1.0, d0 + (down - d0) * k / SUB)
            between = (1 - b) / (NARROW - 1) + FLOOR / NARROW
            for g in self.groups:
                g.advance((b * d + FLOOR * 0.5) / between, (b * (1 - d) + FLOOR * 0.5) / between)
            self.step += 1
        self.before = (beat, down)
        return self._read()

    def _read(self) -> Beat | None:
        """Reports a beat when the most likely position enters a new one."""
        total = sum(g.cells.sum() for g in self.groups)
        tops = [int(g.cells.argmax()) for g in self.groups]
        best = max((0, 1), key=lambda i: self.groups[i].cells.flat[tops[i]])
        group = self.groups[best]
        lane, count, cell = np.unravel_index(tops[best], group.cells.shape)
        top = group.cells[lane, count, cell]
        if self.at:  # carrying on: the most likely position close to where the count should be, at about the same tempo
            beats, n, g = self.at
            want = (beats + SUB / n) % g.meter
            near = -1.0
            for i in np.nonzero(np.abs(g.n / n - 1) <= 0.08)[0]:
                k = int(g.n[i])
                reach, middle = int(np.ceil(k * 0.12)), int(np.floor(want * k + 0.5))
                p = (np.arange(middle - reach, middle + reach + 1) + k * g.meter) % (k * g.meter)
                c, q = p // k, (g.head[i] + p % k) % k
                v = g.cells[i, c, q]
                j = int(v.argmax())
                if v[j] > near:
                    near, found = v[j], (g, i, c[j], q[j])
            if top < near * HOLD:
                group, lane, count, cell = found
        if total < 1e-60 or total > 1e60:  # only to stay inside the number range
            for g in self.groups:
                g.cells /= total
        n = int(group.n[lane])
        inside = int(cell - group.head[lane]) % n
        self.at = (int(count) + inside / n, n, group)
        start = self.step - inside
        if inside > n * 0.4 or start - self.last < n * 0.6:
            return None
        self.last = start
        in_bar = int(count) + 1
        if in_bar <= self.last_in_bar or not self.bar:
            self.bar += 1
        self.last_in_bar = in_bar
        return Beat(max(0.0, start / self.rate), in_bar, self.bar, group.meter)
