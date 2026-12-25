"""Scenario families `switch` and `deviation`: pattern changes of chosen size and kind.

  hat_only_switch     only the hi-hat (ride, shaker) changes its pattern: a switch of small salience
  bass_only_switch    the bass changes its rhythm under an unchanged drum groove
  pitch_only_switch   same rhythm, new notes (the figure is turned around)
  groove_switch       the kick pattern changes, same number of hits, no level change
  dropped_beat        one beat of silence in everything, inside a bar, then on as before
  pause               half a bar or a bar of general pause at a phrase end inside a section
  chord_substitution  one bar on another chord, then back
  two_bar_pattern     a strict two-bar pattern: variation that BELONGS to the pattern (near miss)

A switch is written by transforming the bars of a layer from a phrase start to the end of its
section and giving them a new pattern name (`<old>~<tag>`): the labels then show one
`pattern_switch` there, in the rhythm facet, the pitch facet or both. The transformations are
functions of the old bar, so equal base keys still mean equal content.

Is "same rhythm, new notes" a switch? Yes, a smaller one: the labels have had the pitch facet from
the start, and the pattern targets count a pitch-only `pattern_switch` with factor 0.6
(`salience.PITCH_ONLY_FACTOR`). Notes that only follow the chords are not a switch (the chord is
part of the phase of a pitch key, not of its name).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable

from gen.compose import tension_tools as T
from gen.compose.drums import _ev
from gen.compose.harmony import ChordSpan
from gen.compose.part import ACCENT, GHOST, NORMAL, Ev, sub_scale
from gen.compose.rand import pick
from gen.compose.sc_build import device_free
from gen.compose.sc_decoy import GROOVES, take
from gen.compose.scenario import ALL, Scn, St, register
from gen.compose.scenario_tools import EPS, base_name, clean, hole, rename_key, rephase_key, sounding
from gen.compose.theory import chord_pcs, chord_symbol, scale_pcs

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry

Transform = Callable[[list[Ev]], list[Ev]]


# ── Switch machinery ─────────────────────────────────────────────────────────


def established(ctx: "Ctx", lid: str, s: int, pitch: bool = False) -> bool:
    """True when the layer runs one pattern through bars s-2 .. s+1 (a switch at `s` is then a
    switch between two established patterns, as the pattern targets require)."""
    p = ctx.parts.get(lid)
    if p is None or s < 2 or s + 2 > ctx.n_bars or not all(p.bars.get(b) for b in range(s - 2, s + 2)):
        return False
    keys = p.pitch if pitch else p.rhythm
    return len({base_name(keys[b]) for b in range(s - 2, s + 2)}) == 1 and p.period[s] != 0 and clean(ctx, lid, s - 2, s + 2)


def switch_points(run: "Run", ctx: "Ctx", reg: "Registry", ok: Callable[[int], bool]) -> list[tuple[int, int]]:
    """(switch bar, end bar) candidates: a phrase start at least 4 bars into a section and 4 bars
    before its end, free of other scenarios and tension devices."""
    out = []
    for sec in ctx.sections:
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        if sec.kind not in GROOVES or "sc" in sec.flags:
            continue
        for s in range(a + max(4, sec.phrase_len), b - 3, max(1, sec.phrase_len)):
            if run.free(s - 1, s + 2) and device_free(reg, s - 2, s + 2) and ok(s):
                out.append((s, b))
    return out


def switch_layer(ctx: "Ctx", lid: str, s: int, e: int, fn: Transform | None, tag: str, rhythm: bool, pitch: bool) -> None:
    """Rename the layer's pattern in bars [s, e) and transform every bar that is plain (bars that
    carry a deviation keep their notes and deviate from the new pattern instead)."""
    p = ctx.parts[lid]
    for bar in range(s, e):
        if not p.on[bar]:
            continue
        if fn is not None and p.bars.get(bar) and not p.dev[bar]:
            p.bars[bar] = sorted(fn(list(p.bars[bar])), key=lambda ev: (ev.pos, ev.pitch))
        if rhythm:
            p.rhythm[bar] = rename_key(p.rhythm[bar], tag)
        if pitch and p.pitch[bar] is not None:
            p.pitch[bar] = rename_key(p.pitch[bar], tag)


def _note_switch(run: "Run", st: St, ctx: "Ctx", lids: list[str], s: int, e: int, facets: list[str], old: dict) -> None:
    """Record a written switch."""
    p = ctx.parts[lids[0]]
    run.note(st, ctx, s, e, layers=lids, facets=facets, pattern_from=old[lids[0]],
             pattern_to=base_name(p.rhythm[s] if "rhythm" in facets else p.pitch[s]))


# ── Transformations ──────────────────────────────────────────────────────────


def hat_grid(ctx: "Ctx", role: str, dense: bool) -> tuple[Transform, str]:
    """Straight 8ths (when the old pattern was denser) or 16ths, accents on the beats."""
    step = (0.5 if dense else 0.25) * sub_scale(ctx.params.ts)
    n = int(round(ctx.params.bar_beats / step))
    evs = [_ev(role, k * step, ACCENT if abs((k * step) % 1.0) < EPS else NORMAL) for k in range(n)]
    return (lambda old: list(evs)), ("~e8" if dense else "~s16")


def bass_grid(ctx: "Ctx", dense: bool) -> tuple[Transform, str]:
    """Quarter notes (when the old line was denser) or driving 8ths on the notes of the old line."""
    step = 1.0 if dense else 0.5 * sub_scale(ctx.params.ts)
    n = int(round(ctx.params.bar_beats / step))

    def fn(old: list[Ev]) -> list[Ev]:
        old = sorted(old, key=lambda e: e.pos)
        at = lambda x: next((e.pitch for e in reversed(old) if e.pos <= x + EPS), old[0].pitch)  # noqa: E731
        return [Ev(pos=k * step, dur=0.9 * step, pitch=at(k * step), acc=ACCENT if k == 0 else NORMAL) for k in range(n)]

    return fn, ("~q4" if dense else "~e8")


def turn_around(old: list[Ev]) -> list[Ev]:
    """Same onsets, the pitches in reverse order; a figure that reads the same backwards gets
    every second onset an octave higher instead."""
    pos = sorted({e.pos for e in old})
    groups = [[e for e in old if e.pos == x] for x in pos]
    new = [replace(e, pos=pos[i], dur=groups[i][0].dur) for i in range(len(pos)) for e in groups[len(pos) - 1 - i]]
    key = lambda evs: sorted((e.pos, e.pitch) for e in evs)  # noqa: E731
    if key(new) == key(old):
        if len(groups) == 1:
            low = min(old, key=lambda e: e.pitch)
            return [replace(e, pitch=e.pitch + 12) if e is low else e for e in old]
        return [replace(e, pitch=e.pitch + 12) if pos.index(e.pos) % 2 else e for e in old]
    return new


def shift_kicks(ctx: "Ctx") -> Transform:
    """Every kick but the one on the downbeat moves an 8th later (same number of hits)."""
    step, bb = 0.5 * sub_scale(ctx.params.ts), ctx.params.bar_beats

    def fn(old: list[Ev]) -> list[Ev]:
        out, used = [], set()
        for e in sorted(old, key=lambda e: e.pos):
            x = e.pos if e.pos < EPS else (e.pos + step) % bb
            while round(x, 4) in used:
                x = (x + step) % bb
            used.add(round(x, 4))
            out.append(replace(e, pos=x))
        return out

    return fn


# ── Switch scenarios ─────────────────────────────────────────────────────────

KEEPERS = ("drums.hat_closed", "drums.ride", "drums.shaker", "drums.hat_open")
PITCH_LAYERS = ("bass.main", "synth.arp", "keys.chords", "keys.piano", "guitar.strum", "guitar.rhythm", "synth.pluck")


def _one_layer_switch(run: "Run", st: St, ctx: "Ctx", reg: "Registry", lids: tuple[str, ...], make, facets: list[str]) -> None:
    """Shared body: pick a layer and a phrase start, transform, record."""
    want = st.params.get("layer")
    lids = (want,) if want else lids
    got = take(st, [(s, e, l) for l in lids for s, e in switch_points(run, ctx, reg, lambda s, l=l: established(ctx, l, s, "rhythm" not in facets))])
    if got is None:
        return run.skip(st, "no_established_pattern")
    s, e, lid = got
    p = ctx.parts[lid]
    old = {lid: base_name(p.rhythm[s] if "rhythm" in facets else p.pitch[s])}
    fn, tag = make(lid, s)
    switch_layer(ctx, lid, s, e, fn, tag, "rhythm" in facets, "pitch" in facets and p.pitched)
    _note_switch(run, st, ctx, [lid], s, e, [f for f in facets if f != "pitch" or p.pitched], old)


def _hat_switch(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Only the time-keeper changes."""
    def make(lid, s):
        p = ctx.parts[lid]
        return hat_grid(ctx, p.role, len({e.pos for e in p.bars[s - 1]}) > 2 * ctx.params.bpb)

    _one_layer_switch(run, st, ctx, reg, KEEPERS, make, ["rhythm"])


def _bass_switch(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Only the bass changes its rhythm (and with it its notes)."""
    def make(lid, s):
        return bass_grid(ctx, len({e.pos for e in ctx.parts[lid].bars[s - 1]}) >= 2 * ctx.params.bpb)

    _one_layer_switch(run, st, ctx, reg, ("bass.main", "bass.sub"), make, ["rhythm", "pitch"])


def _pitch_switch(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Same rhythm, new notes."""
    _one_layer_switch(run, st, ctx, reg, PITCH_LAYERS, lambda lid, s: (turn_around, "~inv"), ["pitch"])


def _groove_switch(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """The kick pattern changes; every other layer goes on."""
    ok = lambda s: established(ctx, "drums.kick", s) and any(e.pos > EPS for e in ctx.parts["drums.kick"].bars[s])  # noqa: E731
    got = take(st, switch_points(run, ctx, reg, ok))
    if got is None:
        return run.skip(st, "no_established_pattern")
    s, e = got
    old = {"drums.kick": base_name(ctx.parts["drums.kick"].rhythm[s])}
    switch_layer(ctx, "drums.kick", s, e, shift_kicks(ctx), "~sh", True, False)
    _note_switch(run, st, ctx, ["drums.kick"], s, e, ["rhythm"], old)


# ── Deviations that are no fills ─────────────────────────────────────────────


def _plain_bars(run: "Run", ctx: "Ctx", reg: "Registry", last_of_phrase: bool) -> list[int]:
    """Bars inside a section (not its first or last) in which no layer deviates; either the last
    bar of a phrase or any other."""
    out = []
    for sec in ctx.sections:
        if sec.kind not in GROOVES or "sc" in sec.flags:
            continue
        for bar in range(sec.start_bar + 1, sec.start_bar + sec.n_bars - 1):
            is_last = (bar - sec.start_bar) % sec.phrase_len == sec.phrase_len - 1
            lids = sounding(ctx, bar, bar + 1)
            if is_last == last_of_phrase and len(lids) >= 2 and run.free(bar, bar + 1) and device_free(reg, bar - 1, bar + 2) \
                    and all(clean(ctx, l, bar, bar + 1) for l in lids):
                out.append(bar)
    return out


def _dropped_beat(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """One inner beat of a bar is silent in every layer."""
    bpb = ctx.params.bpb
    bar = take(st, _plain_bars(run, ctx, reg, False)) if bpb >= 3 else None
    if bar is None:
        return run.skip(st, "no_bar")
    k = float(st.rng.integers(1, bpb - 1))
    done = hole(ctx, list(ctx.parts), bar, k, k + 1.0)
    if not done:
        return run.skip(st, "nothing_on_the_beat")
    run.note(st, ctx, bar, bar + 1, pos0=k, beat=int(k) + 1, t_resume=float(ctx.grid.t(bar, k + 1.0)), layers=done)


def _pause(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """General pause: the second half or the whole of a phrase's last bar is silent."""
    bar = take(st, _plain_bars(run, ctx, reg, True))
    if bar is None:
        return run.skip(st, "no_bar")
    pos = float(pick(st.rng, [ctx.params.bar_beats / 2, 0.0], [0.6, 0.4]))
    done = hole(ctx, list(ctx.parts), bar, pos, ctx.params.bar_beats, resume=False)
    music = [l for l in done if not l.startswith("fx.")]
    if not reg.add("stop", bar, bar + 1, music, pos0=pos, detail="pause"):
        return run.skip(st, "nothing_to_silence")
    run.note(st, ctx, bar, bar + 1, pos0=pos, layers=music, strength=reg.devices[-1]["strength"], release="reentry")


def _substitution(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """One bar a whole tone away (a chord of the key where possible), then back."""
    ch, bpb, bb = ctx.chords, ctx.params.bpb, ctx.params.bar_beats
    scale = set(scale_pcs(ctx.params.tonic, ctx.params.mode))

    def plan(bar):
        inb = ch.in_bar(bar)
        if len(inb) != 1 or ch.pushes(bar) or ch.tied(bar) or ch.pushes(bar - 1) or inb[0][2].beat > bar * bpb + 1e-6 \
                or inb[0][2].beat + inb[0][2].beats < (bar + 1) * bpb - 1e-6:
            return None
        sp = inb[0][2]
        lids = T.pitched_at(ctx, bar, bar + 1, vocals=False)
        if not lids:
            return None
        ks = [k for k in (-2, 2) if set(chord_pcs((sp.root + k) % 12, sp.quality)) <= scale] or ([-2] if sp.quality.startswith("maj") or sp.quality in ("7", "9") else [])
        return (sp, lids, ks) if ks else None

    bars = [b for b in _plain_bars(run, ctx, reg, False) if plan(b)]
    bar = take(st, bars)
    if bar is None:
        return run.skip(st, "no_bar")
    sp, lids, ks = plan(bar)
    k = int(pick(st.rng, ks))
    for lid, part in ctx.parts.items():  # nothing of the old chord rings into the bar (voices go on)
        if part.pitched and not lid.startswith("vocal."):
            T._trim(ctx, part, bar, 0.0)
    for lid in lids:
        part = ctx.parts[lid]
        new = [replace(e, pitch=e.pitch + k, dur=min(e.dur, bb - e.pos)) for e in part.bars[bar]]
        part.deviate(bar, "variation", keep=lambda e: False, add=new)
    i = ch.spans.index(sp)
    end = sp.beat + sp.beats
    pieces = []
    if sp.beat < bar * bpb - 1e-6:
        pieces.append(ChordSpan(sp.beat, bar * bpb - sp.beat, sp.root, sp.quality, sp.numeral, sp.push))
    sub = ChordSpan(float(bar * bpb), float(bpb), (sp.root + k) % 12, sp.quality, "sub", 0.0 if pieces else sp.push)
    pieces.append(sub)
    if end > (bar + 1) * bpb + 1e-6:
        pieces.append(ChordSpan(float((bar + 1) * bpb), end - (bar + 1) * bpb, sp.root, sp.quality, sp.numeral, 0.0))
    ch.spans[i:i + 1] = pieces
    run.note(st, ctx, bar, bar + 1, semitones=k, chord_from=chord_symbol(sp.root, sp.quality), chord_to=sub.symbol, layers=lids)


# ── two_bar_pattern (near miss) ──────────────────────────────────────────────

TWO_BAR_LAYERS = ("drums.kick", "bass.main", "drums.snare", "keys.chords", "keys.piano", "guitar.strum", "guitar.rhythm")


def _two_bar(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Every second bar of a layer gets the same small addition for a whole section: one pattern
    of two bars, no switch and no deviation."""
    step = 0.5 * sub_scale(ctx.params.ts)
    bb = ctx.params.bar_beats
    cands = []
    for sec in ctx.sections:
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        if sec.kind not in GROOVES or sec.n_bars < 8 or "sc" in sec.flags or not run.free(a, b):
            continue
        for lid in TWO_BAR_LAYERS:
            p = ctx.parts.get(lid)
            if p is not None and all(p.bars.get(x) for x in range(a, b)) and p.period[a] != 0 and len({base_name(p.rhythm[x]) for x in range(a, b)}) == 1:
                cands.append((sec, lid))
    got = take(st, cands)
    if got is None:
        return run.skip(st, "no_steady_layer")
    sec, lid = got
    p = ctx.parts[lid]
    n = 0
    for bar in range(sec.start_bar + 1, sec.start_bar + sec.n_bars, 2):
        if not p.dev[bar]:
            evs = p.bars[bar]
            # A position that neither this bar nor the bar before uses: the two bars must differ.
            taken = [e.pos for e in evs] + [e.pos for e in p.bars[bar - 1]]
            free = next((x for x in (bb - step, bb - step / 2, bb - 1.5 * step, bb - 2.5 * step, 0.25, 0.75)
                         if all(abs(y - x) > 1e-6 for y in taken)), None)
            if free is None:
                continue  # (every candidate position is taken: the bar stays as it is)
            last = max(e.pos for e in evs)
            if p.pitched:
                add = [replace(e, pos=free, dur=0.8 * step / 2, tags=()) for e in evs if e.pos == last]
            else:
                add = [_ev(p.role, free, GHOST)]
            p.bars[bar] = sorted(evs + add, key=lambda e: (e.pos, e.pitch))
            n += 1
        p.rhythm[bar] = rephase_key(p.rhythm[bar], ":alt")
        p.pitch[bar] = rephase_key(p.pitch[bar], ":alt") if p.pitch[bar] is not None else None
    for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
        p.period[bar] = max(2, p.period[bar] + p.period[bar] % 2)
    run.note(st, ctx, sec.start_bar, sec.start_bar + sec.n_bars, layers=[lid], period=2, varied_bars=n)


# ── Catalogue ────────────────────────────────────────────────────────────────

SWITCH_LABELS = "one `pattern_switch` of that layer (facet {f}) at a phrase start inside a section; event `scenario` with `layers`, `facets`"

register(Scn(
    "hat_only_switch", "switch", ALL, "neutral",
    practice="the smallest groove change: the hi-hat goes from 8ths to 16ths (or back) in the second half of a verse",
    how="the time-keeper (closed hat, else ride / shaker / open hat) plays straight 16ths, or 8ths when it was denser, "
        "from a phrase start to the end of its section; nothing else changes",
    labels=SWITCH_LABELS.format(f="rhythm"), needs="nothing new; expected salience is small (about 0.1)",
    apply=_hat_switch, pairable=True))

register(Scn(
    "bass_only_switch", "switch", ALL, "neutral",
    practice="the bass moves from a syncopated line to driving 8ths (or to quarters) while the drums stay",
    how="the bass plays 8ths (quarters when it was denser) on the notes of its old line from a phrase start on",
    labels=SWITCH_LABELS.format(f="rhythm and pitch"), needs="nothing new", apply=_bass_switch, pairable=True))

register(Scn(
    "pitch_only_switch", "switch", ALL, "neutral",
    practice="same rhythm, new notes: an arpeggio turned around, a bass figure in another order, a new voicing",
    how="one pitched layer (param `layer`) keeps every onset and plays the pitches of each bar in reverse order "
        "(a figure that is its own mirror gets every second onset an octave higher)",
    labels=SWITCH_LABELS.format(f="pitch only; rhythm ids unchanged"),
    needs="nothing new: counted as a switch with `PITCH_ONLY_FACTOR` 0.6", apply=_pitch_switch, pairable=True))

register(Scn(
    "groove_switch", "switch", ALL, "neutral",
    practice="a switch without any level change: the kick pattern changes (four-on-the-floor to a broken beat, "
             "another syncopation) and the hit count stays",
    how="every kick but the downbeat moves an 8th later from a phrase start to the end of the section",
    labels=SWITCH_LABELS.format(f="rhythm") + "; density id unchanged", needs="nothing new", apply=_groove_switch, pairable=True))

register(Scn(
    "dropped_beat", "deviation", ALL, "neutral",
    practice="a dropped beat: an edit / mute of one beat in the whole mix inside a bar (stutter cuts, tape stops)",
    how="one inner beat of a plain bar is silent in every layer; held notes are cut and struck again after the hole",
    labels="deviation `omit` (+ `extra` for re-struck notes) in every layer; no tension device: the hole is shorter than "
           "a beat can build expectation and ends inside the bar; event `scenario` with `t`, `t_resume`",
    needs="nothing new; one `deviation` event of high salience, no `release`", apply=_dropped_beat, pairable=True))

register(Scn(
    "pause", "deviation", ALL, "tension",
    practice="a general pause inside a section: the band stops for half a bar or a bar and comes back in with the "
             "same groove",
    how="the second half or the whole of the last bar of a phrase (not of the section) is silent in every layer",
    labels="deviation `omit`; `tension_device` stop (hold, detail `pause`, release `reentry`); frame state `silence`",
    needs="nothing new; `release` at the re-entry, no `switch`", apply=_pause, pairable=True))

register(Scn(
    "chord_substitution", "deviation", ALL, "neutral",
    practice="a one-bar chord substitution: the loop takes another chord once (bVII for I, V for IV) and returns",
    how="in one plain bar with a single chord every pitched layer but the voice is moved a whole tone (to a chord of "
        "the key where one exists); the chord track is changed with it",
    labels="deviation `variation` whose facets are `pitch` only; `chords`, `bars[].chords`, `chord_per_beat` show the "
           "substitute (numeral `sub`); event `scenario` with `chord_from`, `chord_to`",
    needs="nothing new (KIND_FACTOR variation 0.7)", apply=_substitution, pairable=True))

register(Scn(
    "two_bar_pattern", "deviation", ALL, "neutral",
    practice="variation that belongs to the pattern: a two-bar groove whose second bar always has the extra note",
    how="every second bar of a steady layer (kick, bass, snare, chords, guitar) gets the same added note for a whole "
        "section; the bars are phases of one pattern (`@...:alt`), period 2",
    labels="NO pattern_switch and NO deviation; rhythm ids alternate (`same_as_1` 0, `same_as_2` 1, `period` 2); event "
           "`scenario` over the section",
    needs="nothing new; `deviation` must stay silent, `same1` falls and `same4` stays high", apply=_two_bar, pairable=True))
