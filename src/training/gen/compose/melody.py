"""Melodic layers built from motifs with phrase structure.

A phrase of L bars (4 or 8) is antecedent + consequent: the motif bar M,
a second motif bar M2, M again, and an open (V, ends on a non-root chord
tone) or closed (C, ends on the root) cadence bar:
    L=4: M  V  M  C            L=8: M M2 M V  M M2 M C
Motifs are drawn once per section kind (all choruses sing the same hook).
Pitches follow the chords: notes on beats snap to chord tones, other notes
to the scale. Styles: vocal (sung line), lead_motif (synth hook), hook_pluck,
vocal_chop (short chops), rap (dense, narrow-range, little repetition),
riff / power (guitar), double (octave / unison double of vocal.lead).
Call and response between a lead and a second melodic layer and octave
doubling are recorded in `ctx.principles`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose.part import ACCENT, GHOST, NORMAL, Ev, Part, sub_scale
from gen.compose.rand import chance, pick
from gen.compose.theory import in_range, scale_pcs
from gen.compose.vocal import cadence_bar, vocal_bar, with_legato

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# Register (lo, hi) per style.
RANGE = {"vocal": (57, 76), "lead_motif": (62, 84), "hook_pluck": (64, 86), "vocal_chop": (60, 79),
         "rap": (50, 60), "riff": (40, 64), "solo": (55, 81)}


def _rhythm(rng: np.random.Generator, style: str, bar_beats: float, density: float,
            scale: float = 1.0) -> list[tuple[float, float]]:
    """One bar of melody rhythm: [(pos, dur)] on a 16th (or 8th) grid (`scale`: see part.sub_scale)."""
    step = 0.25 if style in ("lead_motif", "hook_pluck", "vocal_chop", "rap", "riff", "solo") else 0.5
    if style == "vocal" and chance(rng, 0.4):
        step = 0.25
    step *= scale
    n = int(round(bar_beats / step))
    probs = np.full(n, density)
    for i in range(n):
        pos = i * step
        if abs(pos % 1.0) < 1e-6:
            probs[i] = min(1.0, density + 0.25)  # on-beat preference
    if style == "vocal":
        probs[-max(1, n // 8):] *= 0.3  # breathe at the bar end
    on = [i for i in range(n) if rng.random() < probs[i]]
    if not on:
        on = [0]
    out = []
    for j, i in enumerate(on):
        nxt = on[j + 1] if j + 1 < len(on) else n
        ln = (nxt - i) * step
        if style in ("vocal_chop", "hook_pluck", "rap"):
            ln = min(ln, step * pick(rng, [1, 2]))
        out.append((i * step, ln * (0.92 if style != "rap" else 0.8)))
    return out


def _contour(rng: np.random.Generator, n: int, style: str) -> list[int]:
    """Scale-step moves between consecutive notes (mostly steps, some leaps)."""
    if style == "rap":
        return [int(x) for x in rng.choice([0, 0, 0, 1, -1, 2, -2], size=n)]
    return [int(x) for x in rng.choice([0, 1, -1, 1, -1, 2, -2, 3, -3, 4, -4], size=n,
                                       p=[0.12, 0.2, 0.2, 0.1, 0.1, 0.07, 0.07, 0.05, 0.05, 0.02, 0.02])]


class _Motif:
    """A bar-level motif: rhythm + contour (+ second motif bar and cadences)."""

    def __init__(self, rng: np.random.Generator, style: str, bar_beats: float, density: float, ident: str,
                 scale: float = 1.0, bpm: float = 120.0, chorus: bool = False):
        self.id = ident
        if style == "vocal":
            # Sung lines: syllable-rate note lengths, a breath in every bar, held phrase ends (vocal.py).
            m = vocal_bar(rng, bar_beats, bpm, chorus, 0.5 * scale)
            m2 = vocal_bar(rng, bar_beats, bpm, chorus, 0.5 * scale)
            cad = cadence_bar(m, bar_beats, 0.5 * scale)
            self.m, self.m2, self.cad = with_legato(m), with_legato(m2), with_legato(cad)
            self.c_m = _contour(rng, len(self.m), style)
            self.c_m2 = _contour(rng, len(self.m2), style)
            self.c_cad = self.c_m[:len(self.cad) - 1] + [0]
            return
        self.m = _rhythm(rng, style, bar_beats, density, scale)
        self.m2 = _rhythm(rng, style, bar_beats, density, scale)
        self.c_m = _contour(rng, len(self.m), style)
        self.c_m2 = _contour(rng, len(self.m2), style)
        # Cadence bars: start like M, end on a long note.
        k = max(1, len(self.m) // 2)
        last = self.m[k - 1][0] + max(0.5, self.m[k - 1][1]) if k <= len(self.m) else 0.0
        hold = max(0.5, bar_beats - last - 0.25)
        self.cad = self.m[:k] + ([(last, hold)] if last < bar_beats - 0.25 else [])
        self.c_cad = self.c_m[:k] + [0]


def _snap(pitch: int, pcs: list[int], lo: int, hi: int) -> int:
    """Nearest pitch with a class in `pcs` inside [lo, hi]."""
    best = None
    for d in range(0, 7):
        for c in (pitch - d, pitch + d):
            if c % 12 in pcs and lo <= c <= hi:
                return c
            if best is None and c % 12 in pcs:
                best = c
    return best if best is not None else pitch


def _realise(ctx: "Ctx", bar: int, rhythm: list[tuple[float, float]], contour: list[int], start: int,
             rng_lo: int, rng_hi: int, end_mode: str | None) -> list[Ev]:
    """Rhythm + contour -> notes over the bar's chords (deterministic)."""
    p = ctx.params
    scale = scale_pcs(p.tonic, p.mode)
    # Pitch walking on the scale: index in an extended scale list.
    ext = [o * 12 + pc for o in range(2, 9) for pc in sorted(scale)]
    cur = min(range(len(ext)), key=lambda i: abs(ext[i] - start))
    evs = []
    for j, (pos, dur) in enumerate(rhythm):
        cur = int(np.clip(cur + contour[j % len(contour)], 0, len(ext) - 1))
        pitch = ext[cur]
        while pitch > rng_hi:
            cur -= 7
            pitch = ext[cur]
        while pitch < rng_lo:
            cur += 7
            pitch = ext[cur]
        chord = ctx.chords.at(bar, pos)
        if abs(pos % 1.0) < 1e-6 or (end_mode and j == len(rhythm) - 1):
            pcs = chord.pcs
            if end_mode == "closed" and j == len(rhythm) - 1:
                pcs = [chord.root]
            elif end_mode == "open" and j == len(rhythm) - 1:
                pcs = [pc for pc in chord.pcs if pc != chord.root] or chord.pcs
            pitch = _snap(pitch, pcs, rng_lo, rng_hi)
            cur = min(range(len(ext)), key=lambda i: abs(ext[i] - pitch))
        acc = ACCENT if abs(pos % 2.0) < 1e-6 else NORMAL if abs(pos % 0.5) < 1e-6 else GHOST
        evs.append(Ev(pos=pos, dur=dur, pitch=pitch, acc=acc))
    return evs


def _content(evs: list[Ev]) -> str:
    """Pitch content string of a bar."""
    return ",".join(f"{e.pos:g}:{e.pitch}" for e in evs)


def _phrase_slot(L: int, i: int) -> str:
    """Bar role inside a phrase of L bars."""
    if L >= 8:
        return ["M", "M2", "M", "V", "M", "M2", "M", "C"][i % 8]
    if L == 4:
        return ["M", "V", "M", "C"][i]
    return "M" if i < L - 1 else "C"


def _melodic(ctx: "Ctx", part: Part, style: str, mask: dict[int, bool] | None = None) -> None:
    """Motif-based melody for vocal / lead / pluck / chop / solo styles."""
    p = ctx.params
    rng = ctx.rng
    lo, hi = RANGE.get(style, (60, 80))
    center = (lo + hi) // 2
    motifs: dict[str, _Motif] = {}
    for sec in ctx.sections:
        dens = {"vocal": 0.6, "lead_motif": 0.45, "hook_pluck": 0.5, "vocal_chop": 0.3, "solo": 0.6}.get(style, 0.4)
        if sec.kind in ("chorus", "drop"):
            dens += 0.08
        mkey = f"{sec.kind}:{sec.harm}"
        if mkey not in motifs:
            motifs[mkey] = _Motif(rng, style, p.bar_beats, dens, f"{style}:{sec.kind}{len(motifs)}",
                                    sub_scale(p.ts), bpm=p.bpm, chorus=sec.kind in ("chorus", "drop"))
        mo = motifs[mkey]
        L = sec.phrase_len if style not in ("vocal_chop",) else 2
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar] or (mask is not None and not mask.get(bar, True)):
                continue
            ph = i % L
            slot = _phrase_slot(L, ph) if style != "vocal_chop" else ("M" if ph == 0 else "M2")
            if style == "vocal" and L == 4 and ph == 1:
                slot = "M2"  # a sung 4-bar phrase is two lines; only its last bar is a held cadence
            rhythm, contour, end = {
                "M": (mo.m, mo.c_m, None), "M2": (mo.m2, mo.c_m2, None),
                "V": (mo.cad, mo.c_cad, "open"), "C": (mo.cad, mo.c_cad, "closed")}[slot]
            lift = 3 if sec.kind in ("chorus", "drop") and style == "vocal" else 0  # choruses sit higher
            evs = _realise(ctx, bar, rhythm, contour, center + lift, lo, hi, end)
            part.put(bar, evs, f"{mo.id}:{L}@{ph}", ctx.pkey(bar, f"{mo.id}:{L}", ph, _content(evs)), period=L)
    part.info.update({"style": style, "range": [lo, hi]})


def _rap(ctx: "Ctx", part: Part) -> None:
    """Rap: dense 16th rhythms, narrow pitch range, new rhythm every bar (little repetition)."""
    p = ctx.params
    rng = ctx.rng
    lo, hi = RANGE["rap"]
    for si, sec in enumerate(ctx.sections):
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            dens = 0.55 if sec.kind == "verse" else 0.4
            rhythm = _rhythm(rng, "rap", p.bar_beats, dens, sub_scale(p.ts))
            if i % 4 == 3:  # breath at the end of a 4-bar line group
                rhythm = [r for r in rhythm if r[0] < p.bar_beats - 1.0] or rhythm[:1]
            evs = _realise(ctx, bar, rhythm, _contour(rng, len(rhythm), "rap"), (lo + hi) // 2, lo, hi, None)
            # One "pattern" per section whose bars never repeat (period 0): phase = bar in section.
            part.put(bar, evs, f"rap:{si}@{i}", ctx.pkey(bar, f"rap:{si}", i, _content(evs)), period=0)
    part.info.update({"style": "rap"})


def _riff(ctx: "Ctx", part: Part, style: str) -> None:
    """Guitar riff (single notes, transposed with the chord root) or power-chord 8ths."""
    p = ctx.params
    rng = ctx.rng
    pent = [0, 3, 5, 7, 10] if p.mode != "major" else [0, 2, 4, 7, 9]
    riffs: dict[str, list[tuple[float, float, int]]] = {}
    for sec in ctx.sections:
        solo = "solo" in sec.flags
        fam = "solo" if solo else "lift" if sec.kind == "chorus" else "main"
        if fam not in riffs and not solo:
            if style == "power" or (fam == "lift" and chance(rng, 0.5)):
                pat = pick(rng, ["x.x.x.x.x.x.x.x.", "x.......x.......", "x..x..x.x..x..x.", "x...x...x...x.x."])
                riffs[fam] = [(i * p.bar_beats / 16, p.bar_beats / 16 * 1.8, -1) for i, c in enumerate(pat) if c == "x"]
            else:
                rh = _rhythm(rng, "riff", p.bar_beats, 0.45, sub_scale(p.ts))
                riffs[fam] = [(pos, dur, int(pick(rng, pent))) for pos, dur in rh]
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            if solo:
                continue
            evs = []
            for pos, dur, deg in riffs[fam]:
                chord = ctx.chords.at(bar, pos)
                root = in_range(chord.root, 40, 51, 45)
                if deg < 0:  # power chord: root, fifth, octave
                    for iv in (0, 7, 12):
                        evs.append(Ev(pos=pos, dur=dur, pitch=root + iv, acc=ACCENT if pos == 0 else NORMAL))
                else:
                    evs.append(Ev(pos=pos, dur=dur, pitch=root + 12 + deg, acc=ACCENT if pos == 0 else NORMAL))
            rk = f"riff:{fam}"
            part.put(bar, evs, f"{rk}@0", ctx.pkey(bar, rk, 0, _content(evs)))
    # Solo sections: a fast melodic line on the same layer.
    solo_bars = {b for s in ctx.sections if "solo" in s.flags for b in range(s.start_bar, s.start_bar + s.n_bars)}
    if solo_bars:
        saved = {b: ctx.on[part.id][b] for b in range(ctx.n_bars)}
        for b in range(ctx.n_bars):
            ctx.on[part.id][b] = b in solo_bars
        _melodic(ctx, part, "solo")
        for b, v in saved.items():
            ctx.on[part.id][b] = v or b in solo_bars
    part.info["style"] = style


def double_of(ctx: "Ctx", part: Part, src: Part) -> None:
    """Octave (or unison) double of another layer in the bars where both play."""
    shift = pick(ctx.rng, [12, 0, -12], [0.6, 0.25, 0.15])
    bars = []
    for bar in range(ctx.n_bars):
        if not ctx.on[part.id][bar] or bar not in src.bars:
            continue
        evs = [Ev(pos=e.pos, dur=e.dur, pitch=e.pitch + shift, acc=e.acc, tags=tuple(t for t in e.tags))
               for e in src.bars[bar]]
        part.put(bar, evs, f"double:{src.rhythm[bar]}", ctx.pkey(bar, "double", 0, _content(evs)), period=src.period[bar])
        part.dev[bar] = list(src.dev[bar])
        bars.append(bar)
    if bars:
        ctx.principle("octave_doubling" if shift else "unison_doubling", [src.id, part.id], bars, shift=shift)
    part.info.update({"style": "double", "shift": shift, "source": src.id})


def compose_melody(ctx: "Ctx", part: Part, style: str, mask: dict[int, bool] | None = None) -> None:
    """Dispatch a melodic layer."""
    if style == "rap":
        _rap(ctx, part)
    elif style in ("riff", "power"):
        _riff(ctx, part, style)
    elif style == "vocal_chop":
        _melodic(ctx, part, "vocal_chop", mask)
    else:
        _melodic(ctx, part, style if style in RANGE else "lead_motif", mask)
