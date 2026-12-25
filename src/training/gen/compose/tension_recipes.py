"""Recipes: which tension devices a section transition gets, per genre.

One recipe is drawn per boundary, so devices do not all stack every time; a few add-ons can join
(a bass walk-up under a crescendo, a one-beat stop after a build). A realistic share of
transitions gets nothing new (`none`), minor transitions (not into a chorus) mostly nothing.

What each recipe models:
  band    crescendo   the pre-chorus lift: the whole band digs in over 2-16 bars, the drummer
                      moves to floor-tom 8ths, snare on all four or open hi-hat; often a bass
                      walk-up, sometimes the vocal line climbing, a cymbal swell, a 2-bar fill
          build_fill  a fill over 2 or 4 bars into the chorus (not only the usual one bar)
          stop        the band stops for the last beat, half bar or bar; drums or voice may go on
          tacet       drums out for 1-2 bars, back in on the chorus
          swell       a held guitar / organ chord fading in, or a cymbal swell
          halftime    a bridge in half-time, full time again in the chorus
          ritardando  (tension.plan) slowing down into the last chorus;  key lift for the last chorus
  pop     thin_build  the pre-chorus thins out (drums drop to the kick on every beat, or to the
                      backbeat without kick and bass), then a snare build 8ths -> 16ths, often a riser
          snare_build / riser / reverse swell / filter_open on pads and keys / stop (the one-beat
          or one-bar silence) / lift (vocal line climbing + crescendo)
          breakdown_chorus  the last chorus starts without drums and bass, the beat comes back
                      in the middle (with a short build);  key lift for the last chorus (rare)
  hiphop  beat_cut    drums (and mostly the 808 / bass) cut for the last beat, half bar or bar
          hat_roll    trap: the hi-hat accelerates into the hook, sometimes an 808 slide up
          riser / reverse swell;  strip: the last bars of the verse are drums and voice only
          underwater  the beat is low-passed down over 1-2 bars and opens on the hook
          tag_stop    everything but the voice stops;  intro filter opening into the first verse
All weights are estimates (see tension.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose import tension_drums as D
from gen.compose import tension_tools as T
from gen.compose.drums import _ev
from gen.compose.melody import RANGE
from gen.compose.part import ACCENT
from gen.compose.rand import chance, pick, pick_weighted
from gen.compose.tension import Boundary, Registry

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# Recipe weights for the entry of a chorus / hook ("main") per genre (hip-hop: per drum style).
MAIN = {
    "band": {"none": 0.2, "crescendo": 0.32, "build_fill": 0.16, "stop": 0.1, "tacet": 0.08, "swell": 0.14},
    "pop": {"none": 0.2, "thin_build": 0.22, "snare_build": 0.14, "riser": 0.12, "filter_open": 0.1, "stop": 0.1, "lift": 0.12},
    "trap": {"none": 0.26, "beat_cut": 0.2, "hat_roll": 0.2, "riser": 0.16, "strip": 0.08, "underwater": 0.06, "tag_stop": 0.04},
    "boombap": {"none": 0.4, "beat_cut": 0.24, "strip": 0.13, "riser": 0.07, "underwater": 0.08, "tag_stop": 0.08},
}
MINOR_P = {"band": 0.14, "pop": 0.14, "hiphop": 0.08}  # other transitions that get a small device
KEY_LIFT_P = {"band": 0.05, "pop": 0.04, "hiphop": 0.0}  # last chorus a tone / semitone higher
HALFTIME_P = 0.15  # band: a bridge before a chorus played in half-time
BREAKDOWN_CHORUS_P = 0.18  # pop: the last chorus starts without drums and bass
INTRO_FILTER_P = {"hiphop": 0.2, "pop": 0.08}  # the intro is low-passed and opens into the verse
# A pre-chorus exists to lead into the chorus, and the section before the last chorus (bridge,
# solo, breakdown) is where songs build longest: there "none" is rarer and spans are longer.
NONE_SCALE_PRE = 0.35  # factor on the weight of "none" after a pre-chorus / before the last chorus
LONG_BUILD_P = {"band": 0.45, "pop": 0.4, "hiphop": 0.15}  # the device spans the whole section (<= 16 felt bars)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _span(rng: np.random.Generator, B: Boundary, opts: list[int], w: list[float], whole_pre: float = 0.0) -> int:
    """Length in bars of a device before the boundary: one of `opts` (felt bars) that fits into
    the previous section and leaves a bar of it untouched; a short pre-chorus can be used whole,
    and so can the bridge / solo / breakdown before the last chorus (the long build)."""
    n = B.prev.n_bars
    if B.prev.kind in ("prechorus", "buildup") and n <= 8 * B.unit and chance(rng, whole_pre):
        return n
    if whole_pre > 0 and B.last and B.prev.kind in ("bridge", "break") and 4 <= n <= 16 * B.unit \
            and chance(rng, LONG_BUILD_P[B.genre]):
        return n
    cand = [(o * B.unit, x) for o, x in zip(opts, w) if o * B.unit <= n - 1]
    if not cand:
        return max(1, min(n - 1, opts[0] * B.unit))
    return int(pick(rng, [c[0] for c in cand], [c[1] for c in cand]))


def _main(rng: np.random.Generator, B: Boundary, table: dict[str, float]) -> str:
    """Draw the recipe of a chorus entry ("none" is rarer where songs are expected to build)."""
    w = dict(table)
    if B.prev.kind in ("prechorus", "buildup") or (B.last and B.prev.kind in ("bridge", "break")):
        w["none"] *= NONE_SCALE_PRE
    return pick_weighted(rng, w)


def _everything(ctx: "Ctx", b0: int, b1: int, vocals: bool = True) -> list[str]:
    """All layers but effects with notes in bars [b0, b1)."""
    return T.drums_at(ctx, b0, b1) + T.pitched_at(ctx, b0, b1, vocals)


def _sounds_before(ctx: "Ctx", B: Boundary, bar: int) -> bool:
    """True when the section before the boundary has notes before `bar` (a stop or a drum
    tacet from `bar` on must not leave a section without any note)."""
    return any(p.bars.get(b) for lid, p in ctx.parts.items() if not lid.startswith("fx.")
               for b in range(B.prev.start_bar, bar))


def _stop(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary, device: str, lids: list[str],
          pos_w: list[float], scale: float = 1.0, **extra) -> float | None:
    """Silence at the end of the bar before the boundary, from the last beat / the half bar / the
    bar line on (`pos_w` = weights of these three). Returns the cut position."""
    bb = ctx.params.bar_beats
    pos = float(pick(rng, [bb - 1, bb / 2, 0.0], pos_w))
    if not _sounds_before(ctx, B, B.b - 1):
        return None  # the stop would be all there is of the section
    done = T.cut(ctx, lids, B.b - 1, pos)
    return pos if reg.add(device, B.b - 1, B.b, done, pos0=pos, scale=scale, **extra) else None


def _riser(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary, n: int) -> None:
    """A riser, or a reverse swell (noise sweep) when the track has no riser sound."""
    lid = "fx.riser" if "fx.riser" in ctx.parts and chance(rng, 0.7) else "fx.sweep"
    reg.add("riser" if lid == "fx.riser" else "reverse", B.b - n, B.b, T.riser(ctx, reg.next, B.b - n, B.b, lid))


# ── Band ─────────────────────────────────────────────────────────────────────


def _band_crescendo(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """The pre-chorus lift (see module docstring)."""
    g = ctx.grid
    n = _span(rng, B, [2, 4, 8, 16], [0.3, 0.4, 0.22, 0.08], whole_pre=0.8)
    b0 = B.b - n
    cut_pos = None
    if not B.stopped and chance(rng, 0.12):  # the band stops on the last beat / half bar after the lift
        cut_pos = float(pick(rng, [ctx.params.bar_beats - 1, ctx.params.bar_beats / 2]))
    t_end = g.t(B.b - 1, cut_pos) if cut_pos is not None else None
    tex = pick(rng, [None, "toms", "snare4", "openhat"], [0.4, 0.25, 0.2, 0.15])
    if B.prev.start_bar in reg.halftime:
        tex = None  # a half-time bridge keeps its feel up to the chorus
    if tex is not None and ctx.params.ts == (4, 4):
        D.lift_drums(ctx, tex, max(b0, B.b - 4), B.b)
    if "bass.main" in ctx.parts and chance(rng, 0.35):
        k = min(n, int(pick(rng, [1, 2], [0.6, 0.4])))
        reg.add("bass_climb", B.b - k, B.b, T.bass_climb(ctx, reg.next, "bass.main", B.b - k, B.b, t_end))
    if "vocal.lead" in ctx.parts and chance(rng, 0.25):
        k = min(n, 4)
        voices = [l for l in ("vocal.lead", "vocal.double") if l in ctx.parts]
        reg.add("vocal_climb", B.b - k, B.b,
                T.vocal_climb(ctx, reg.next, voices, B.b - k, B.b, int(pick(rng, [2, 3, 4])), RANGE["vocal"][1] + 3, t_end))
    if n >= 4 and cut_pos is None and not B.stopped and chance(rng, 0.25):
        reg.add("build_fill", B.b - 2, B.b, D.build_fill(ctx, reg.next, B.b - 2, B.b), has_fill=True)
    if cut_pos is None and chance(rng, 0.2):
        k = min(n, int(pick(rng, [1, 2])))
        reg.add("cymbal_swell", B.b - k, B.b, D.cymbal_swell(ctx, reg.next, B.b - k, B.b))
    lo, hi = float(rng.uniform(0.72, 0.85)), float(rng.uniform(1.1, 1.22))
    reg.add("crescendo", b0, B.b, T.crescendo(ctx, reg.next, _everything(ctx, b0, B.b), b0, B.b, lo, hi, t_end), detail=tex)
    if cut_pos is not None:
        lids = _everything(ctx, B.b - 1, B.b, vocals=chance(rng, 0.5))
        reg.add("stop", B.b - 1, B.b, T.cut(ctx, lids, B.b - 1, cut_pos), pos0=cut_pos)  # (n >= 1 bar of lift before it)
    D.crash(ctx, B.b)


def _swell(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """A held chord fading in on a guitar / organ / pad, or a cymbal swell, over 1-2 bars."""
    n = min(B.prev.n_bars - 1, int(pick(rng, [1, 2])) * B.unit)
    if n < 1:
        return
    cands = [l for l in ("guitar.power", "keys.organ", "keys.pad", "guitar.rhythm", "guitar.strum", "keys.chords", "keys.piano")
             if l in ctx.parts and ctx.parts[l].bars.get(B.b - 1)]
    if cands and chance(rng, 0.7):
        reg.add("swell", B.b - n, B.b, T.swell(ctx, reg.next, cands[0], B.b - n, B.b, float(rng.uniform(-16.0, -10.0))))
        if chance(rng, 0.3):
            reg.add("cymbal_swell", B.b - n, B.b, D.cymbal_swell(ctx, reg.next, B.b - n, B.b))
    else:
        reg.add("cymbal_swell", B.b - n, B.b, D.cymbal_swell(ctx, reg.next, B.b - n, B.b))


def band(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """Recipe of one band transition."""
    if not B.main:
        if B.nxt.kind not in ("outro",) and chance(rng, MINOR_P["band"]):
            _swell(ctx, rng, reg, B)
        return
    r = _main(rng, B, MAIN["band"])
    if B.stopped and r in ("stop", "tacet", "build_fill"):
        return  # the arrangement already stops in the bar before (band_dynamics)
    if r == "crescendo":
        _band_crescendo(ctx, rng, reg, B)
    elif r == "build_fill":
        n = min(B.prev.n_bars - 1, int(pick(rng, [2, 4], [0.7, 0.3])))
        if n >= 2:
            reg.add("build_fill", B.b - n, B.b, D.build_fill(ctx, reg.next, B.b - n, B.b), has_fill=True)
            D.crash(ctx, B.b)
    elif r == "stop":
        keep_drums = chance(rng, 0.35)  # the drum fill leads in alone
        lids = T.pitched_at(ctx, B.b - 1, B.b, vocals=chance(rng, 0.5)) + ([] if keep_drums else T.drums_at(ctx, B.b - 1, B.b))
        _stop(ctx, rng, reg, B, "stop", lids, [0.25, 0.4, 0.35], scale=0.7 if keep_drums else 1.0)
    elif r == "tacet":
        n = min(B.prev.n_bars - 1, int(pick(rng, [1, 2], [0.6, 0.4])))
        if not _sounds_before(ctx, B, B.b - n):
            return
        done = sorted({l for b in range(B.b - n, B.b) for l in T.cut(ctx, T.drums_at(ctx, b, b + 1), b, 0.0)})
        reg.add("tacet", B.b - n, B.b, done)
        D.crash(ctx, B.b)
    elif r == "swell":
        _swell(ctx, rng, reg, B)


# ── Pop ──────────────────────────────────────────────────────────────────────


def _kick4(ctx: "Ctx", b0: int, b1: int) -> None:
    """The kick alone on every beat (the thinned pre-chorus of dance-pop)."""
    part = ctx.parts.get("drums.kick")
    if part is None:
        return
    for bar in range(b0, b1):
        part.put(bar, [_ev("kick", float(k), ACCENT) for k in range(ctx.params.bpb)], "tthin:kick4@0")
        part.dev[bar] = []
        ctx.on[part.id][bar] = True


def _thin_build(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """Pre-chorus thinning, then a snare build in its second half."""
    n = _span(rng, B, [4, 8], [0.6, 0.4], whole_pre=0.8)
    if n < 4:
        return _snare_build(ctx, rng, reg, B)
    b0, half = B.b - n, B.b - n // 2
    drums = T.drums_at(ctx, b0, B.b)
    if chance(rng, 0.5):  # only the kick stays, on every beat
        gone = T.strip(ctx, [l for l in drums if l != "drums.kick"], b0, B.b)
        _kick4(ctx, b0, B.b)
        how = "kick_on_every_beat"
    else:  # kick and bass leave, backbeat and hats stay
        gone = T.strip(ctx, [l for l in ("drums.kick", "bass.main") if l in ctx.parts], b0, B.b)
        how = "no_kick_no_bass"
    reg.add("thin", b0, B.b, gone, detail=how)
    reg.add("snare_build", half, B.b, D.snare_build(ctx, reg.next, half, B.b))
    if chance(rng, 0.3):
        _riser(ctx, rng, reg, B, int(pick(rng, [n // 2, n])))
    D.crash(ctx, B.b)


def _snare_build(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """A snare build of 1, 2 or 4 bars; live kits play a fill over the bars instead."""
    n = _span(rng, B, [1, 2, 4], [0.25, 0.5, 0.25])
    if ctx.meta_info.get("live_drums") and n >= 2 and ctx.params.ts == (4, 4):
        reg.add("build_fill", B.b - n, B.b, D.build_fill(ctx, reg.next, B.b - n, B.b), has_fill=True)
    else:
        reg.add("snare_build", B.b - n, B.b, D.snare_build(ctx, reg.next, B.b - n, B.b))
    D.crash(ctx, B.b)


def _pop_filter(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary, n: int) -> None:
    """Low-pass opening on the harmony layers over n bars."""
    lids = [l for l in T.pitched_at(ctx, B.b - n, B.b, vocals=False) if not l.startswith("bass.")]
    reg.add("filter_open", B.b - n, B.b, T.filter_ramp(ctx, reg.next, lids, B.b - n, B.b, float(rng.uniform(0.2, 0.4)), 1.0))


def pop(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """Recipe of one pop transition."""
    if not B.main:
        if B.nxt.kind == "verse" and B.prev.kind == "intro" and B.prev.n_bars >= 4 and chance(rng, INTRO_FILTER_P["pop"]):
            _intro_filter(ctx, rng, reg, B)
        elif B.nxt.kind != "outro" and not B.stopped and chance(rng, MINOR_P["pop"]):
            if chance(rng, 0.6):
                _riser(ctx, rng, reg, B, min(B.prev.n_bars - 1, int(pick(rng, [1, 2]))) or 1)
            else:
                _stop(ctx, rng, reg, B, "stop", _everything(ctx, B.b - 1, B.b), [1.0, 0.0, 0.0])
        return
    if B.last and B.nxt.n_bars >= 8 and chance(rng, BREAKDOWN_CHORUS_P):
        return _breakdown_chorus(ctx, rng, reg, B)
    r = _main(rng, B, MAIN["pop"])
    if B.stopped and r in ("stop", "thin_build", "snare_build"):
        return
    if r == "thin_build":
        _thin_build(ctx, rng, reg, B)
    elif r == "snare_build":
        _snare_build(ctx, rng, reg, B)
    elif r == "riser":
        _riser(ctx, rng, reg, B, _span(rng, B, [2, 4, 8], [0.4, 0.4, 0.2], whole_pre=0.5))
    elif r == "filter_open":
        _pop_filter(ctx, rng, reg, B, _span(rng, B, [4, 8], [0.6, 0.4], whole_pre=0.8))
    elif r == "stop":
        _stop(ctx, rng, reg, B, "stop", _everything(ctx, B.b - 1, B.b, vocals=chance(rng, 0.6)), [0.35, 0.35, 0.3])
    elif r == "lift":
        n = _span(rng, B, [2, 4], [0.5, 0.5], whole_pre=0.3)
        voices = [l for l in ("vocal.lead", "vocal.double") if l in ctx.parts]
        if voices and ctx.styles.get("vocal.lead") == "vocal":
            k = min(n, 4)
            reg.add("vocal_climb", B.b - k, B.b,
                    T.vocal_climb(ctx, reg.next, voices, B.b - k, B.b, int(pick(rng, [2, 3, 4])), RANGE["vocal"][1] + 3))
        if "bass.main" in ctx.parts and chance(rng, 0.3):
            reg.add("bass_climb", B.b - 1, B.b, T.bass_climb(ctx, reg.next, "bass.main", B.b - 1, B.b))
        lo, hi = float(rng.uniform(0.75, 0.88)), float(rng.uniform(1.08, 1.2))
        reg.add("crescendo", B.b - n, B.b, T.crescendo(ctx, reg.next, _everything(ctx, B.b - n, B.b), B.b - n, B.b, lo, hi))
    if r in ("snare_build", "riser", "lift") and not B.stopped and chance(rng, 0.12):
        _stop(ctx, rng, reg, B, "stop", _everything(ctx, B.b - 1, B.b), [1.0, 0.0, 0.0])  # the one-beat hole
    if r in ("snare_build", "thin_build") and chance(rng, 0.15):
        _pop_filter(ctx, rng, reg, B, min(B.prev.n_bars - 1, 4) or 1)


def _breakdown_chorus(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """The last chorus starts without drums and bass; they return in its middle after a short build."""
    n = B.nxt.n_bars
    half = B.b + (n // 2 if n < 16 else 8)
    lids = T.drums_at(ctx, B.b, half) + [l for l in ("bass.main",) if l in ctx.parts]
    if not reg.add("breakdown_chorus", B.b, half, T.strip(ctx, lids, B.b, half)):
        return
    if chance(rng, 0.65):
        k = int(pick(rng, [1, 2], [0.5, 0.5]))
        reg.add("snare_build", half - k, half, D.snare_build(ctx, reg.next, half - k, half))
    D.crash(ctx, half)


def _intro_filter(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """The intro is low-passed and opens into the first verse (up to 8 bars)."""
    n = min(B.prev.n_bars, 8 * B.unit)
    lids = _everything(ctx, B.b - n, B.b, vocals=False)
    reg.add("filter_open", B.b - n, B.b, T.filter_ramp(ctx, reg.next, lids, B.b - n, B.b, float(rng.uniform(0.12, 0.3)), 1.0),
            detail="intro")


# ── Hip-hop ──────────────────────────────────────────────────────────────────


def hiphop(ctx: "Ctx", rng: np.random.Generator, reg: Registry, B: Boundary) -> None:
    """Recipe of one hip-hop transition."""
    trap = ctx.params.drum_style == "trap"
    bb = ctx.params.bar_beats
    if not B.main:
        if B.nxt.kind == "verse" and B.prev.kind == "intro" and B.prev.n_bars >= 4 and chance(rng, INTRO_FILTER_P["hiphop"]):
            _intro_filter(ctx, rng, reg, B)
        elif B.nxt.kind != "outro" and not B.stopped and chance(rng, MINOR_P["hiphop"]):
            lids = T.drums_at(ctx, B.b - 1, B.b) + [l for l in ("bass.main",) if l in ctx.parts]
            _stop(ctx, rng, reg, B, "beat_cut", lids, [0.7, 0.3, 0.0])
        return
    r = _main(rng, B, MAIN["trap" if trap else "boombap"])
    if B.stopped and r in ("beat_cut", "tag_stop", "hat_roll"):
        return  # the beat already drops out here (variation.mutes)
    slide = False
    if r == "beat_cut":
        with_bass = chance(rng, 0.7)
        lids = T.drums_at(ctx, B.b - 1, B.b) + [l for l in ("bass.main",) if with_bass and l in ctx.parts]
        _stop(ctx, rng, reg, B, "beat_cut", lids, [0.3, 0.4, 0.3])
        slide = not with_bass
        if chance(rng, 0.25 if trap else 0.1):  # a riser / reverse swell runs into the hole
            _riser(ctx, rng, reg, B, _span(rng, B, [1, 2], [0.5, 0.5]))
    elif r == "hat_roll":
        beats = int(pick(rng, [2, 4])) if bb >= 4 else int(bb)
        reg.add("hat_roll", B.b - 1, B.b, D.hat_roll(ctx, reg.next, B.b - 1, beats), pos0=bb - beats, has_fill=True)
        slide = True
    elif r == "riser":
        _riser(ctx, rng, reg, B, _span(rng, B, [1, 2, 4], [0.3, 0.45, 0.25], whole_pre=0.5))
    elif r == "strip":
        n = _span(rng, B, [2, 4], [0.6, 0.4])
        lids = [l for l in T.pitched_at(ctx, B.b - n, B.b, vocals=False) if not l.startswith("bass.") or chance(rng, 0.6)]
        reg.add("strip", B.b - n, B.b, T.strip(ctx, lids, B.b - n, B.b))
    elif r == "underwater":
        n = _span(rng, B, [1, 2], [0.5, 0.5])
        lids = _everything(ctx, B.b - n, B.b, vocals=False)
        reg.add("underwater", B.b - n, B.b, T.filter_ramp(ctx, reg.next, lids, B.b - n, B.b, 1.0, float(rng.uniform(0.12, 0.3))))
    elif r == "tag_stop":
        _stop(ctx, rng, reg, B, "tag_stop", _everything(ctx, B.b - 1, B.b, vocals=False), [0.0, 0.5, 0.5])
    if slide and trap and "bass.main" in ctx.parts and chance(rng, 0.35):
        reg.add("slide_808", B.b - 1, B.b, T.slide_808(ctx, reg.next, "bass.main", B.b - 1, int(pick(rng, [12, 7]))),
                pos0=bb - 1.0)


# ── Whole-section devices ────────────────────────────────────────────────────


def sections_pass(ctx: "Ctx", rng: np.random.Generator, reg: Registry) -> None:
    """Devices that span a section: the half-time bridge of a band."""
    if ctx.params.genre != "band":
        return
    secs = ctx.sections
    for i, s in enumerate(secs[:-1]):
        if s.kind == "bridge" and "solo" not in s.flags and s.n_bars >= 4 and secs[i + 1].kind == "chorus" \
                and chance(rng, HALFTIME_P):
            a, b = s.start_bar, s.start_bar + s.n_bars
            if reg.add("halftime", a, b, D.halftime(ctx, a, b)):
                reg.halftime.add(a)


RECIPES = {"band": band, "pop": pop, "hiphop": hiphop}
