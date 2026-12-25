"""Chord timeline: progressions per section laid out with the harmonic rhythm.

The progression of a section's harmonic group loops from the section start
(so every section begins on the first chord of its progression). Three-chord
progressions hold their last chord twice as long (I V IV -> 1+1+2 units), the
common way to fit three chords into a 4-unit phrase.

Chord placement ("harmonic rhythm figure", `_figure`): real music does not change every chord on
the bar line. Each harmonic group gets a figure over its progression loop that says, per chord,
where it arrives: on the bar line, anticipated by an 8th or a 16th ("push": the band hits the new
chord on the 4-and and holds it over the bar line), or late on the middle of the bar (the previous
chord is held across the bar line). A group can also end its loop with a passing chord on the last
two beats (turnaround). The figure repeats with the loop, as in a song. The shares are estimates
(no chord-onset corpus on this machine): benchmark target is that about every second change of a
track with chord changes is off the bar line, with some tracks fully straight.

Parts that play chords adapt their rhythm with `comp_onsets`: a hit on every chord arrival, the
pushed hit held over the bar line (tied) or struck again on the 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.rand import chance, pick, pick_weighted
from gen.compose.templates import TrackParams
from gen.compose.theory import chord_pcs, chord_symbol, parse_numeral

# Share of the chord changes of a loop that are anticipated ("push amount"), drawn once per track
# so a song has one harmonic feel: {amount: weight}. Estimates, see the module docstring.
PUSH_AMOUNT = {
    "band": {0.0: 0.2, 0.3: 0.25, 0.5: 0.3, 0.8: 0.25}, "pop": {0.0: 0.2, 0.3: 0.25, 0.5: 0.3, 0.8: 0.25},
    "house": {0.0: 0.25, 0.35: 0.35, 0.7: 0.4}, "dnb": {0.0: 0.25, 0.4: 0.4, 0.7: 0.35},
    "hiphop": {0.0: 0.35, 0.3: 0.35, 0.6: 0.3}, "techno": {0.0: 0.6, 0.5: 0.4},
}
LATE_P = 0.12  # share of changes that come on the middle of the bar instead (previous chord held)
# Probability that a harmonic group ends its loop with a passing chord (turnaround).
TURNAROUND_P = {"band": 0.18, "pop": 0.18, "hiphop": 0.12, "house": 0.06, "dnb": 0.06, "techno": 0.0}


@dataclass
class ChordSpan:
    """One chord occurrence on the global beat axis."""

    beat: float  # global counted-beat position of the chord start
    beats: float  # length in counted beats
    root: int  # pitch class
    quality: str
    numeral: str
    push: float = 0.0  # beats by which the chord arrives before its bar line (0 = not anticipated)

    @property
    def pcs(self) -> list[int]:
        """Pitch classes of the chord."""
        return chord_pcs(self.root, self.quality)

    @property
    def symbol(self) -> str:
        """Chord symbol, e.g. 'Am7'."""
        return chord_symbol(self.root, self.quality)


class ChordTrack:
    """All chords of a track with fast lookup by (bar, pos)."""

    def __init__(self, spans: list[ChordSpan], bpb: int):
        self.spans = spans
        self.bpb = bpb

    def at(self, bar: int, pos: float) -> ChordSpan:
        """Chord sounding at the position (last span starting at or before it)."""
        g = bar * self.bpb + pos + 1e-6
        lo, hi = 0, len(self.spans) - 1
        while lo < hi:  # binary search for the last start <= g
            mid = (lo + hi + 1) // 2
            if self.spans[mid].beat <= g:
                lo = mid
            else:
                hi = mid - 1
        return self.spans[lo]

    def in_bar(self, bar: int) -> list[tuple[float, float, ChordSpan]]:
        """[(pos in bar, length in beats clipped to the bar, span)] for one bar."""
        b0, b1 = bar * self.bpb, (bar + 1) * self.bpb
        out = []
        for s in self.spans:
            e = s.beat + s.beats
            if e <= b0 + 1e-9 or s.beat >= b1 - 1e-9:
                continue
            a = max(s.beat, b0)
            out.append((a - b0, min(e, b1) - a, s))
        return out

    def pushes(self, bar: int) -> list[float]:
        """Positions in the bar where an anticipated chord arrives (it belongs to the next bar line)."""
        b0 = bar * self.bpb
        return [s.beat - b0 for s in self.spans if s.push > 0 and b0 - 1e-9 <= s.beat < b0 + self.bpb - 1e-9]

    def tied(self, bar: int) -> bool:
        """True when the bar starts inside a chord that was anticipated in the previous bar."""
        s = self.at(bar, 0.0)
        return s.push > 0 and s.beat < bar * self.bpb - 1e-9 and s.beat + s.push > bar * self.bpb - 1e-9

    def bar_key(self, bar: int) -> str:
        """Harmony id key of a bar: chord symbols with their positions."""
        return " ".join(f"{p:g}:{s.symbol}" for p, _, s in self.in_bar(bar))


def _figure(rng: np.random.Generator, params: TrackParams, n: int, unit: float, amount: float) -> list[float]:
    """Placement of each chord of an n-chord loop: 0 on its bar line, -0.5 / -0.25 anticipated by an
    8th / 16th, +half a bar late. Only for chords of at least a bar in 4/4 and 3/4."""
    bpb = params.bpb
    if n < 2 or unit < bpb or params.ts == (6, 8):
        return [0.0] * n
    # 16th pushes belong to slower, funkier material; fast tempi push by an 8th.
    p16 = 0.3 if params.bpm < 118 or params.genre in ("house", "hiphop") else 0.0
    fig = []
    for _ in range(n):
        r = rng.random()
        if r < amount:
            fig.append(-0.25 if chance(rng, p16) else -0.5)
        elif amount > 0 and r < amount + LATE_P and bpb == 4:  # a straight track stays straight
            fig.append(bpb / 2.0)
        else:
            fig.append(0.0)
    return fig


def _turnaround(rng: np.random.Generator, params: TrackParams, prog: list[str]) -> str | None:
    """Passing chord for the last two beats of a loop: the dominant (or bVII / IV), never the
    loop's last or first chord again."""
    if len(prog) < 2 or params.bpb != 4 or not chance(rng, TURNAROUND_P.get(params.genre, 0.0)):
        return None
    minor = params.mode in ("minor", "dorian", "phrygian", "harmonic_minor")
    cands = ["bVII", "V", "iv"] if minor else ["V", "IV", "bVII"]
    taken = (parse_numeral(prog[0], 0)[0], parse_numeral(prog[-1], 0)[0])
    cands = [c for c in cands if parse_numeral(c, 0)[0] not in taken]
    return pick(rng, cands, [0.5, 0.3, 0.2][:len(cands)]) if cands else None


def build_chords(rng: np.random.Generator, params: TrackParams, sections: list[SectionPlan]) -> ChordTrack:
    """Lay out the progressions over all sections, then apply each group's placement figure."""
    spans: list[ChordSpan] = []
    bpb = params.bpb
    amount = float(pick_weighted(rng, PUSH_AMOUNT[params.genre]))
    figs: dict[str, tuple[list[float], str | None]] = {}
    for sec in sections:
        harm = sec.harm if sec.harm in params.progs else "A"
        prog = params.progs[harm].split()
        unit = params.bars_per_chord.get(sec.harm, 1.0) * bpb  # beats per chord
        if harm not in figs:
            figs[harm] = (_figure(rng, params, len(prog), unit, amount), _turnaround(rng, params, prog) if unit >= bpb else None)
        fig, turn = figs[harm]
        lens = [unit] * len(prog)
        if len(prog) == 3:
            lens = [unit, unit, 2 * unit]
        beat = sec.start_bar * bpb
        end = (sec.start_bar + sec.n_bars) * bpb
        i = 0
        first = len(spans)
        idx: list[int] = []  # loop index of every span of this section
        while beat < end - 1e-9:
            rn = prog[i % len(prog)]
            root, q = parse_numeral(rn, params.tonic)
            ln = min(lens[i % len(prog)], end - beat)
            # Merge with the previous span when the same chord continues (one-chord loops).
            if spans and spans[-1].root == root and spans[-1].quality == q and abs(spans[-1].beat + spans[-1].beats - beat) < 1e-9 \
                    and len(prog) == 1:
                spans[-1].beats += ln
            else:
                spans.append(ChordSpan(beat=beat, beats=ln, root=root, quality=q, numeral=rn))
                idx.append(i % len(prog))
                # Turnaround: the last chord of the loop gives its last two beats to a passing chord
                # (not at the very end of the section, where the next section takes over).
                if turn and i % len(prog) == len(prog) - 1 and ln >= bpb and beat + ln < end - 1e-9:
                    troot, tq = parse_numeral(turn, params.tonic)
                    spans[-1].beats -= 2.0
                    spans.append(ChordSpan(beat=beat + ln - 2.0, beats=2.0, root=troot, quality=tq, numeral=turn))
                    idx.append(-1)
            beat += ln
            i += 1
        # Placement figure: move the arrival of chords inside the section (never its first chord).
        for k in range(first + 1, len(spans)):
            li = idx[k - first] if k - first < len(idx) else -1
            sh = fig[li] if li >= 0 else 0.0
            cur, prev = spans[k], spans[k - 1]
            on_line = abs(cur.beat / bpb - round(cur.beat / bpb)) < 1e-9
            if sh == 0.0 or not on_line or cur.root == prev.root and cur.quality == prev.quality:
                continue
            if prev.beats + sh < 2.0 - 1e-9 or cur.beats - sh < 2.0 - 1e-9:
                continue  # both chords keep at least two beats
            prev.beats += sh
            cur.beat += sh
            cur.beats -= sh
            cur.push = -sh if sh < 0 else 0.0
    params.extra["harmony"] = {"push_amount": amount, "figures": {h: {"placement": f, "turnaround": t} for h, (f, t) in figs.items()}}
    return ChordTrack(spans, bpb)


def comp_onsets(chords: ChordTrack, bar: int, ons: list[float], tie: bool, on_prev: bool = True,
                on_next: bool = True) -> tuple[list[float], str, dict[float, float]]:
    """Adapt a comping rhythm (onset positions of one bar) to the bar's chord placement.

    A hit is added on every chord arrival inside the bar that the rhythm misses. After an
    anticipated chord (push) the rhythm's later hits of the bar are dropped: the push is held.
    With `tie` the pushed chord is held over the bar line and the hit on the 1 of the next bar is
    dropped (when the part plays in both bars); without it the chord is struck again on the 1.

    Returns (onsets, signature, extra hold in beats per pushed onset). The signature is "0" for an
    unchanged bar and otherwise names exactly what changed, so it can be the phase of a base
    pattern key: same pattern and signature -> same onset grid.
    """
    starts = [pos for pos, _, _ in chords.in_bar(bar) if pos > 1e-9]
    add = [c for c in starts if not any(abs(c - o) < 1e-6 for o in ons)]
    out = sorted(set(round(o, 6) for o in ons) | set(round(c, 6) for c in add))
    pushes = chords.pushes(bar)
    for c in pushes:
        out = [o for o in out if o <= c + 1e-6]
    tied = tie and on_prev and chords.tied(bar)
    if tied and len(out) > 1:
        out = [o for o in out if o > 1e-6]
    else:
        tied = False
    hold: dict[float, float] = {}
    if tie and on_next:
        later = [o for o in ons if o > 1e-6]
        for c in pushes:  # held over the bar line until the next bar's first remaining hit
            hold[round(c, 6)] = min(later) if later else 1.0
    if not add and not pushes and not tied:
        return out, "0", hold
    sig = ("t" if tied else "") + "".join(f"a{c:g}" for c in add if c not in pushes) + "".join(f"p{c:g}" for c in pushes)
    return out, sig + ("h" if hold else ""), hold
