"""Harmony layers: chord stabs, pads, piano / organ comping, arpeggios,
one-note sequences and strummed guitar.

Voicings use voice leading (`theory.voice_lead`): each chord takes the
voicing closest to the previous one. The pitch key of a bar therefore
contains the voiced pitches themselves, which keeps the label exact even
when the first pass through a loop is voiced differently from later passes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.harmony import comp_onsets
from gen.compose.part import ACCENT, GHOST, NORMAL, Ev, Part, sub_scale
from gen.compose.rand import chance, pick, tnormal
from gen.compose.theory import guitar_voicing, in_range, voice_lead
from gen.compose.variation import comp_clip

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# Comping rhythms per style (16 steps per 4/4 bar; '-' = hold the previous chord).
RHYTHMS = {
    "stab_off": [("off", "..x...x...x...x."), ("off_late", "..x...x...x...xx"), ("off2", "......x.......x.")],
    "stab_syn": [("syn1", "x..x..x...x..x.."), ("syn2", "...x..x....x..x."), ("syn3", "x.....x...x....."),
                 ("syn4", "..x..x..x.....x."), ("syn5", "x..x......x..x..")],
    "piano_house": [("ph1", "x..x..x...x.x..."), ("ph2", "..x..x.x..x..x.."), ("ph3", "x..x..x.x..x..x.")],
    # Syncopated comps (3+3+2 groupings, anticipated beat 3) are as common in pop piano as block chords.
    "piano_comp": [("block4", "x...x...x...x..."), ("block8", "x.x.x.x.x.x.x.x."), ("push", "x...x..xx...x..."),
                   ("whole", "x..............."), ("half", "x.......x......."), ("syn332", "x..x..x.x..x..x."),
                   ("antic", "x..x....x.x....."), ("push2", "x.....x...x..x.."), ("tresillo", "x..x..x........."),],
}
STRUMS = [("dduudu", "D...D.U.U.D.U..."), ("d8", "D.D.D.D.D.D.D.D."), ("du8", "D.U.D.U.D.U.D.U."),
          ("folk", "D...D.U...U.D.U."), ("d4", "D...D...D...D..."), ("push", "D.....U.U.D.U...")]
# 16th-note strumming (the hand moves in 16ths): what guitarists play at slow and medium tempi.
STRUMS16 = [("d16", "D.DUD.DUD.DUD.DU"), ("funk16", "D..UD.DU.UD.D.DU"), ("ballad16", "D...D.DU.UDUD.DU")]
STRUM16_MAX_BPM = 112.0
PAD_HOLD_BARS = 2  # a held pad is struck again after this many bars (samples decay)


def strum_clip(rng, rhythm: str) -> list[str]:
    """Bar-to-bar variations of a strum pattern (added strokes: down on the beat, up between)."""
    return comp_clip(rng, rhythm, lambda i: "D" if i % 4 == 0 else "U")


def strum_pool(bpm: float) -> list[tuple[str, str]]:
    """Strum patterns available at a tempo."""
    return STRUMS + (STRUMS16 if bpm < STRUM16_MAX_BPM else [])
ARPS = {"up": [0, 1, 2, 3], "down": [3, 2, 1, 0], "updown": [0, 1, 2, 3, 2, 1], "alt": [0, 2, 1, 3], "pend": [0, 2, 1, 2]}


def _scaled(s: str, bar_beats: float) -> list[tuple[float, str]]:
    """Pattern string -> [(pos, char)] scaled to the bar (non-'.' characters)."""
    step = bar_beats / len(s)
    return [(i * step, c) for i, c in enumerate(s) if c != "."]


def _meter_rhythm(ts: tuple[int, int], kind: str) -> str:
    """Simple comping rhythm for 3/4 and 6/8 (12 steps)."""
    if ts == (3, 4):
        return {"pad": "x...........", "stab": "....x...x...", "strum": "D...D.U.D.U."}.get(kind, "x...x...x...")
    return {"pad": "x...........", "stab": "x.....x.....", "strum": "D.D.U.D.D.U."}.get(kind, "x.x.x.x.x.x.")


class _Voicer:
    """Remembers the last voicing for voice leading."""

    def __init__(self, lo: int, hi: int, n: int):
        self.lo, self.hi, self.n = lo, hi, n
        self.prev: list[int] | None = None

    def __call__(self, span) -> list[int]:
        v = voice_lead(span.pcs, self.prev, self.lo, self.hi, self.n)
        self.prev = v
        return v


def _chord_events(ctx: "Ctx", part: Part, bar: int, rhythm: str, voicer: _Voicer, dur_frac: float) -> tuple[list[Ev], str]:
    """Block chords on the rhythm's onsets, adapted to the chord placement of the bar (a hit on
    every chord arrival, pushed chords held); returns the events and the placement signature."""
    p = ctx.params
    base = [pos for pos, _ in _scaled(rhythm, p.bar_beats)]
    ons, sig, hold = comp_onsets(ctx.chords, bar, base, part.info.get("tie_push", True),
                                 ctx.is_on(part.id, bar - 1), ctx.is_on(part.id, bar + 1))
    pushes = [round(c, 6) for c in ctx.chords.pushes(bar)]
    evs = []
    for j, pos in enumerate(ons):
        nxt = ons[j + 1] if j + 1 < len(ons) else p.bar_beats
        span = ctx.chords.at(bar, pos)
        # A chord change between onsets ends the note at the change.
        for cpos, _, _ in ctx.chords.in_bar(bar):
            if pos < cpos < nxt:
                nxt = cpos
        pushed = round(pos, 6) in pushes
        dur = max(0.1, (nxt - pos) * dur_frac) + hold.get(round(pos, 6), 0.0)
        acc = ACCENT if (pos == 0 or pushed) else NORMAL
        for pitch in voicer(span):
            evs.append(Ev(pos=pos, dur=dur, pitch=pitch, acc=acc, tags=("push",) if pushed else ()))
    return evs, sig


def _content(evs: list[Ev]) -> str:
    """Pitch content string of a bar (positions and pitches)."""
    return ",".join(f"{e.pos:g}:{e.pitch}" for e in sorted(evs, key=lambda e: (e.pos, e.pitch)))


def _comp(ctx: "Ctx", part: Part, style: str) -> None:
    """Stabs, pads, piano / organ comping."""
    p = ctx.params
    rng = ctx.rng
    lo = {"pad": 50, "organ": 50, "piano": 52, "chords": 55}.get(part.role, 52)
    n_voices = 4 if style in ("pad", "piano_comp", "piano_house") else pick(rng, [3, 4], [0.5, 0.5])
    voicer = _Voicer(lo, lo + 24, n_voices)
    # Pads mostly hold a chord for as long as it lasts instead of striking it again every bar;
    # comping parts tie a pushed chord over the bar line or strike it again on the 1.
    part.info["hold"] = style == "pad" and chance(rng, 0.65)
    part.info["tie_push"] = chance(rng, 0.7)
    bpb = p.bpb
    # Hip-hop keys are chopped, syncopated figures as often as plain block chords.
    pool = RHYTHMS.get(style, RHYTHMS["stab_syn"])
    if p.genre == "hiphop" and style == "piano_comp":
        pool = pool + RHYTHMS["stab_syn"] + RHYTHMS["piano_house"]
    clips: dict[str, list[str]] = {}  # one clip of bar-to-bar variations per rhythm name
    fam_r: dict[str, tuple[str, str]] = {}
    for sec in ctx.sections:
        fam = "lift" if sec.kind in ("chorus", "drop") else "soft" if sec.kind in ("break", "intro", "outro") else "main"
        if fam not in fam_r:
            if style == "pad":
                fam_r[fam] = ("pad", "x" + "." * 15)
            elif fam != "main" and "main" in fam_r and chance(rng, 0.55):
                fam_r[fam] = fam_r["main"]
            elif fam == "soft" and style in ("piano_comp", "piano_house"):
                fam_r[fam] = pick(rng, [("whole", "x..............."), ("half", "x.......x.......")])
            else:
                fam_r[fam] = pick(rng, pool)
        name, rhythm = fam_r[fam]
        if p.ts != (4, 4):
            name, rhythm = f"meter_{style}", _meter_rhythm(p.ts, "pad" if style == "pad" else "stab")
        if name not in clips:
            clips[name] = comp_clip(rng, rhythm) if (p.ts == (4, 4) and style != "pad") else [rhythm]
        clip = clips[name]
        for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
            if not ctx.on[part.id][bar]:
                continue
            if name == "pad" or style == "pad":
                evs = []  # one sustained chord per chord span in the bar
                struck = []
                for cpos, ln, span in ctx.chords.in_bar(bar):
                    if part.info["hold"]:
                        first = int((span.beat + 1e-9) // bpb)  # bar in which the chord arrives
                        if span.beat < bar * bpb - 1e-9 and ctx.is_on(part.id, bar - 1) and (bar - first) % PAD_HOLD_BARS:
                            continue  # still held from the bar before
                        # Hold to the end of the chord, at most PAD_HOLD_BARS bars and while the part plays.
                        last = bar
                        while last + 1 < first + PAD_HOLD_BARS * (1 + (bar - first) // PAD_HOLD_BARS) \
                                and ctx.is_on(part.id, last + 1):
                            last += 1
                        ln = min(span.beat + span.beats, (last + 1) * bpb) - (bar * bpb + cpos)
                    for pitch in voicer(span):
                        evs.append(Ev(pos=cpos, dur=ln * 0.98, pitch=pitch, acc=NORMAL))
                    struck.append(cpos)
                rk, sig = "pad", ",".join(f"{c:g}" for c in struck) or "-"
            else:
                frac = 0.45 if style.startswith("stab") else 0.9
                ph = (bar - sec.start_bar) % len(clip)
                evs, sig = _chord_events(ctx, part, bar, clip[ph], voicer, frac)
                rk, sig = f"{style}:{name}", f"{ph}" if sig == "0" else f"{ph}:{sig}"
            part.put(bar, evs, f"{rk}@{sig}", ctx.pkey(bar, rk, sig, _content(evs)))


def _arp(ctx: "Ctx", part: Part, style: str) -> None:
    """Arpeggio of chord tones (16ths or 8ths) or a one-note 16th sequence."""
    p = ctx.params
    rng = ctx.rng
    rate = (pick(rng, [0.25, 0.5], [0.7, 0.3]) if p.bpm < 150 else 0.5) * sub_scale(p.ts)
    if style == "seq_one_note":
        gate = pick(rng, ["x.xx.x.xx.x.x.xx", "xx.xx.xx.xx.x.x.", "x..x..x..x..x.x.", "xxxxxxxxxxxxxxxx"])
        octs = pick(rng, ["0000000000000000", "0000000100000001", "0010001000100010"])
    else:
        order = ARPS[pick(rng, list(ARPS))]
        span_oct = pick(rng, [1, 2], [0.6, 0.4])
    center = int(rng.integers(60, 70))
    part.info.update({"style": style, "rate": rate})
    for bar in range(ctx.n_bars):
        if not ctx.on[part.id][bar]:
            continue
        evs = []
        n = int(round(p.bar_beats / rate))
        for k in range(n):
            pos = k * rate
            span = ctx.chords.at(bar, pos)
            if style == "seq_one_note":
                ch_i = int(k * 16 / n)
                if gate[ch_i] == ".":
                    continue
                pitch = in_range(span.root, center - 6, center + 6, center) + 12 * int(octs[ch_i])
                acc = ACCENT if ch_i % 4 == 0 else NORMAL if ch_i % 2 == 0 else GHOST
            else:
                tones = sorted(in_range(pc, center - 5, center + 7, center) for pc in span.pcs)
                tones = (tones + [t + 12 for t in tones])[: max(3, len(span.pcs)) * span_oct]
                # The arp restarts at each chord change (index counted from the chord start).
                idx = int(round((bar * p.bpb + pos - span.beat) / rate))
                pitch = tones[order[idx % len(order)] % len(tones)]
                acc = ACCENT if abs(pos % 1.0) < 1e-6 else NORMAL
            evs.append(Ev(pos=pos, dur=rate * 0.8, pitch=pitch, acc=acc))
        rk = f"{style}:{rate:g}"
        part.put(bar, evs, f"{rk}@0", ctx.pkey(bar, rk, 0, _content(evs)))


def strum_bar(ctx: "Ctx", part: Part, bar: int, rhythm: str, fret: int, strum_ms: float) -> tuple[list[Ev], str]:
    """One bar of strummed guitar from a D/U rhythm string (one note per string).

    Down strokes play all strings low -> high, up strokes the top four strings
    high -> low (lighter); the strum spread is part of the micro-timing (`Ev.strum`).
    The rhythm follows the chord placement (`harmony.comp_onsets`): a pushed chord is a full,
    accented stroke that rings over the bar line. Returns the events and the placement signature.
    """
    p = ctx.params
    stroke = {round(pos, 6): c for pos, c in _scaled(rhythm, p.bar_beats)}
    ons, sig, hold = comp_onsets(ctx.chords, bar, list(stroke), part.info.get("tie_push", True),
                                 ctx.is_on(part.id, bar - 1), ctx.is_on(part.id, bar + 1))
    pushes = [round(c, 6) for c in ctx.chords.pushes(bar)]
    evs = []
    for j, pos in enumerate(ons):
        nxt = ons[j + 1] if j + 1 < len(ons) else p.bar_beats
        span = ctx.chords.at(bar, pos)
        for cpos, _, _ in ctx.chords.in_bar(bar):  # let go at a chord change
            if pos < cpos < nxt:
                nxt = cpos
        pushed = round(pos, 6) in pushes
        strings = guitar_voicing(span.root, span.quality, fret)
        down = pushed or stroke.get(round(pos, 6), "D" if abs(pos % 1.0) < 1e-6 else "U") == "D"
        if not down:
            strings = strings[-4:][::-1]  # up strokes hit the top strings, high to low
        n = len(strings)
        for s_i, pitch in enumerate(strings):
            off = strum_ms / 1000.0 * s_i / max(1, n - 1) * (1.0 if down else 0.7)
            evs.append(Ev(pos=pos, dur=max(0.15, (nxt - pos) * 0.95) + hold.get(round(pos, 6), 0.0), pitch=pitch,
                          acc=ACCENT if (pushed or (down and pos % 1.0 == 0)) else NORMAL if down else GHOST,
                          tags=("strum", "down" if down else "up") + (("push",) if pushed else ()), strum=off))
    return evs, sig


def _strum(ctx: "Ctx", part: Part) -> None:
    """Strummed guitar: one note per string, strum offsets, down / up strokes."""
    p = ctx.params
    rng = ctx.rng
    strum_ms = tnormal(rng, 22.0, 6.0, 10.0, 40.0)  # total time of a full down strum
    fret = int(rng.integers(1, 8))
    part.info["tie_push"] = chance(rng, 0.6)
    pool = strum_pool(p.bpm)
    clips: dict[str, list[str]] = {}
    fam_r: dict[str, tuple[str, str]] = {}
    for sec in ctx.sections:
        fam = "lift" if sec.kind in ("chorus", "drop") else "soft" if sec.kind in ("break", "intro", "outro", "bridge") else "main"
        if fam not in fam_r:
            if fam != "main" and "main" in fam_r and chance(rng, 0.5):
                fam_r[fam] = fam_r["main"]
            elif fam == "soft" and chance(rng, 0.5):
                fam_r[fam] = ("whole", "D...............")
            else:
                fam_r[fam] = pick(rng, pool)
        name, rhythm = fam_r[fam]
        if p.ts != (4, 4):
            name, rhythm = "meter_strum", _meter_rhythm(p.ts, "strum")
        if name not in clips:
            clips[name] = strum_clip(rng, rhythm) if p.ts == (4, 4) else [rhythm]
        clip = clips[name]
        for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
            if not ctx.on[part.id][bar]:
                continue
            ph = (bar - sec.start_bar) % len(clip)
            evs, sig = strum_bar(ctx, part, bar, clip[ph], fret, strum_ms)
            rk, sig = f"strum:{name}", f"{ph}" if sig == "0" else f"{ph}:{sig}"
            part.put(bar, evs, f"{rk}@{sig}", ctx.pkey(bar, rk, sig, _content(evs)))
    part.info.update({"strum_ms": strum_ms})


def compose_keys(ctx: "Ctx", part: Part, style: str) -> None:
    """Dispatch a harmony layer to its generator."""
    part.info["style"] = style
    if style in ("arp", "seq_one_note"):
        _arp(ctx, part, style)
    elif style == "strum":
        _strum(ctx, part)
    else:
        _comp(ctx, part, style)
