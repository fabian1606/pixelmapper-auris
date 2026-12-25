"""Rhythm of sung vocal lines: phrases with a breath, note lengths from a syllable rate.

The vocal line is rendered by a real voice sample or a sampled melody instrument, so it has to
be phrased like singing, not like a sequencer line:

  - notes are syllables: their length comes from a syllable rate in syllables per second, so
    the same line is written in 8ths at 90 BPM and in quarters at 160 BPM;
  - a bar is one sung phrase: it starts on or shortly after the 1, runs for two to three
    beats, its last note is held, and the bar ends with a rest of at least an 8th (the breath);
  - choruses use longer notes than verses (held hook notes);
  - lengths are mixed (8th, dotted 8th, quarter, dotted quarter, half), which puts notes
    before the beat: sung pop lines are syncopated, they do not sit on every beat;
  - cadence bars end on one long note.

Numbers are estimates, not corpus statistics (no vocal note annotations on this machine):
syllable rate while singing 2.5-4.5 per second in verses and 1.5-3.0 in choruses, inside the
2-5 per second usually given for sung pop verses; the breath is half a beat to 2 beats per bar.
Over a whole sung section (breaths and held notes included) that gives about 1.5-2.5 notes per
second and a median note of 0.3-0.5 s.
"""

from __future__ import annotations

import numpy as np

from gen.compose.rand import pick

# Syllables per second while singing (lo, hi), drawn once per motif.
SYLLABLE_RATE = {"verse": (2.5, 4.5), "chorus": (1.5, 3.0)}
LEGATO = 0.95  # sung notes connect inside a phrase
NOTE_EIGHTHS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)  # note lengths in 8th notes (16th .. half)


def vocal_bar(rng: np.random.Generator, bar_beats: float, bpm: float, chorus: bool, eighth: float) -> list[tuple[float, float]]:
    """One sung bar as nominal [(pos, length)] in counted beats (`eighth` = length of an 8th)."""
    lo, hi = SYLLABLE_RATE["chorus" if chorus else "verse"]
    target = (bpm / 60.0) / float(rng.uniform(lo, hi))  # counted beats per syllable
    values = [k * eighth for k in NOTE_EIGHTHS if k >= 1.0 or target < 1.3 * eighth]
    w = [float(np.exp(-0.5 * (np.log(v / target) / 0.45) ** 2)) + 1e-3 for v in values]
    start = float(pick(rng, [0.0, eighth, 2 * eighth], [0.45, 0.3, 0.25]))
    rest = float(pick(rng, [eighth, 2 * eighth, 3 * eighth, 4 * eighth], [0.3, 0.4, 0.2, 0.1] if not chorus else [0.1, 0.45, 0.3, 0.15]))
    end = bar_beats - rest
    if end - start < 2 * eighth:  # short bars (6/8): sing from the 1, short breath
        start, end = 0.0, bar_beats - 2 * eighth
    notes: list[tuple[float, float]] = []
    pos = start
    while pos < end - 1e-9:
        d = min(float(pick(rng, values, w)), end - pos)
        if end - pos - d < min(values) - 1e-9:  # no room for another syllable: this one fills the phrase
            d = end - pos
        notes.append((pos, d))
        pos += d
    # Held phrase end: the last syllable rings into the breath, leaving at least half an 8th of silence.
    lp, ld = notes[-1]
    notes[-1] = (lp, min(ld + rest * float(rng.uniform(0.2, 0.7)), bar_beats - lp - 0.5 * eighth))
    return notes


def cadence_bar(bar: list[tuple[float, float]], bar_beats: float, eighth: float) -> list[tuple[float, float]]:
    """Cadence version of a sung bar: its first half, then one long held note to the breath."""
    head = [n for n in bar if n[0] < bar_beats / 2 - 1e-9][:max(1, len(bar) // 2)]
    last = head[-1][0] + head[-1][1] if head else 0.0
    last = min(last, bar_beats - 3 * eighth)
    head = [(p, min(d, last - p)) for p, d in head if p < last - 1e-9]
    return head + [(last, bar_beats - last - eighth)]


def with_legato(bar: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sounding lengths: inner notes connect, the nominal length is the time to the next syllable."""
    return [(p, d * LEGATO) for p, d in bar]
