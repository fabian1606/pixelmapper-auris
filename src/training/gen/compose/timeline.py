"""Time grid of a track: meter, tempo curve, beat / bar times and the mapping
from musical positions (bar, beat position) to seconds.

Musical positions are `(bar, pos)` with `pos` in counted beats from the bar
line (float, e.g. 1.5 = the "and" of beat 2 in 4/4). Inside a beat the time
is interpolated linearly between the two surrounding beat times, so a tempo
curve (human drift, ritardando) bends every subdivision consistently.
"""

from __future__ import annotations

import numpy as np

from gen.compose.rand import chance, tnormal


class TimeGrid:
    """Beat times of a whole track plus position <-> time conversions."""

    def __init__(self, beats_per_bar: int, beat_unit: int, n_bars: int, beat_times: np.ndarray):
        self.bpb = beats_per_bar
        self.beat_unit = beat_unit
        self.n_bars = n_bars
        # n_bars * bpb + 1 entries: the last one is the end of the last bar.
        self.beat_times = np.asarray(beat_times, dtype=np.float64)

    # ── Conversions ──
    def t(self, bar: int, pos: float) -> float:
        """Seconds of position `pos` (counted beats) in bar `bar`."""
        g = bar * self.bpb + pos
        i = int(np.floor(g + 1e-9))
        bt = self.beat_times
        last = len(bt) - 1
        if i >= last:  # beyond the grid end: extrapolate with the last beat length
            return float(bt[last] + (g - last) * (bt[last] - bt[last - 1]))
        if i < 0:
            return float(bt[0] + g * (bt[1] - bt[0]))
        return float(bt[i] + (g - i) * (bt[i + 1] - bt[i]))

    def bar_start(self, bar: int) -> float:
        """Time of the bar line of `bar`."""
        return self.t(bar, 0.0)

    def bar_end(self, bar: int) -> float:
        """Time of the next bar line."""
        return self.t(bar + 1, 0.0)

    def beat_len(self, bar: int, pos: float = 0.0) -> float:
        """Length (s) of the beat containing the position."""
        return self.t(bar, np.floor(pos) + 1.0) - self.t(bar, np.floor(pos))

    def bar_len(self, bar: int) -> float:
        """Length (s) of a bar."""
        return self.bar_end(bar) - self.bar_start(bar)

    @property
    def end(self) -> float:
        """Time of the final bar line."""
        return float(self.beat_times[-1])


# ── Tempo curves ─────────────────────────────────────────────────────────────


def constant_tempo(bpm: float, n_beats: int, t0: float) -> np.ndarray:
    """Beat times for a machine-steady tempo (n_beats + 1 entries)."""
    return t0 + np.arange(n_beats + 1) * (60.0 / bpm)


def human_tempo(rng: np.random.Generator, bpm: float, bpb: int, section_bars: list[tuple[int, int, str]],
                t0: float, n_bars: int, holds: list[dict] | None = None) -> tuple[np.ndarray, list[dict]]:
    """Beat times of a live band with slow tempo drift.

    Model (per beat): tempo = bpm * (1 + wander + push + change) where
      - wander: smooth random walk (AR(1) on bars, interpolated to beats),
        +-1..3 % (measured live drift of rock drummers is a few percent),
      - push: +0.5..2 % in choruses / high-energy sections (bands rush),
      - change: rare step tempo change at a section boundary (+-3..8 %),
      - ritardando over the last 1..4 bars (40 % of songs) down to -10..-30 %.
      - holds (optional, planned by tension.py, no random draws here): a ritardando
        into a section start, `{"bar": release bar, "bars": n, "depth": d, "fermata": f}`:
        the tempo falls by `d` over the n bars before the bar, the last beat is held
        `f` times as long, and the band is back in tempo on the release bar.
    `section_bars` is [(start_bar, n_bars, kind), ...]. Returns the beat
    times and the tempo events (for the labels).
    """
    events: list[dict] = []
    # Bar-level wander: AR(1) with a slow time constant, scaled to the amount.
    amount = tnormal(rng, 0.015, 0.008, 0.004, 0.035)
    phi = 0.93
    w = np.zeros(n_bars + 1)
    for b in range(1, n_bars + 1):
        w[b] = phi * w[b - 1] + rng.normal(0.0, 1.0) * np.sqrt(1 - phi**2)
    w = w / (np.std(w) + 1e-9) * amount
    rel = np.zeros(n_bars + 1)
    rel += w
    push = tnormal(rng, 0.01, 0.006, 0.0, 0.025)
    level = 0.0
    for i, (sb, nb, kind) in enumerate(section_bars):
        if i > 0 and chance(rng, 0.06):  # occasional deliberate tempo change
            level += float(rng.choice([-1, 1])) * tnormal(rng, 0.05, 0.02, 0.03, 0.08)
            events.append({"type": "tempo_change", "bar": sb, "rel": level})
        if kind in ("chorus", "drop"):
            rel[sb: sb + nb] += push
        rel[sb: sb + nb + (1 if i == len(section_bars) - 1 else 0)] += level
    rit_bars = 0
    if chance(rng, 0.4):
        rit_bars = int(rng.integers(1, 5))
        depth = tnormal(rng, 0.18, 0.07, 0.08, 0.3)
        ramp = np.linspace(0, 1, rit_bars + 1) ** 1.5 * depth
        rel[n_bars - rit_bars:] -= ramp
        events.append({"type": "ritardando", "bar": n_bars - rit_bars, "depth": depth})
    # Beat-level tempo: interpolate bar values (beat b at bar b/bpb).
    n_beats = n_bars * bpb
    xb = np.arange(n_beats) / bpb
    rel_beats = np.interp(xb, np.arange(n_bars + 1), rel)
    tempo = bpm * (1.0 + rel_beats)
    durs = 60.0 / tempo
    for h in holds or []:
        a, b = (h["bar"] - h["bars"]) * bpb, h["bar"] * bpb
        if a < 0 or b > n_beats or b <= a:
            continue
        durs[a:b] /= 1.0 - h["depth"] * (np.arange(1, b - a + 1) / (b - a)) ** 1.5
        durs[b - 1] *= h.get("fermata", 1.0)
        events.append({"type": "ritardando", "bar": h["bar"] - h["bars"], "depth": h["depth"], "bars": h["bars"],
                       "fermata": h.get("fermata", 1.0), "release_bar": h["bar"]})
    bt = np.concatenate([[t0], t0 + np.cumsum(durs)])
    return bt, events


def swing_shift(pos_in_beat: float, swing: float, unit: float = 0.25) -> float:
    """Delay (in beats) of a straight position under `swing` (0.5 = straight).

    Swing pairs notes of length `unit` beats (0.25 = 16th swing, 0.5 = 8th
    swing): the second note of each pair moves from `unit` to `2*unit*swing`.
    """
    pair = 2 * unit
    r = pos_in_beat % pair
    if abs(r - unit) < 1e-6:
        return pair * swing - unit
    return 0.0
