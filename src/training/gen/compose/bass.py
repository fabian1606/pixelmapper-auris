"""Bass lines: per genre style, written per bar from a rhythm template and a
degree sequence applied to the chord at each onset.

Degrees: R root, O octave, 5 fifth, 3 third (of the chord), b7 minor seventh
of the chord when present, A approach note (a scale step / semitone towards
the next chord's root; only right before a chord change, else root).
Styles: offbeat, syncopated, octave, follow_kick, rolling16, rumble, reese,
dnb_sub, sub_follow, root8, walking, 808 (trap glides).

Variation inside the groove (what bass players and producers do instead of looping one bar):
  - phrase variant: every 2nd / 4th / 8th bar the template plays a variant (octave or fifth on
    the last note plus a 16th pickup, or a left-out note); the variant is a phase of the pattern;
  - in-between notes: a bass that follows the kick adds its own notes between the kick hits
    (fifths, octaves, approach notes) from a 2-bar figure drawn per track - boom bap and 808 lines
    are busier than their kick;
  - chord placement: a note on every chord arrival, pushed chords held (`harmony.comp_onsets`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.harmony import comp_onsets
from gen.compose.part import ACCENT, NORMAL, Ev, Part, sub_scale
from gen.compose.rand import chance, pick
from gen.compose.theory import in_range, scale_pcs

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# Rhythm templates (16 steps per 4/4 bar) with degree sequences.
TEMPLATES = {
    "offbeat": [("off_R", "..x...x...x...x.", "RRRR"), ("off_RO", "..x...x...x...x.", "RRRO"),
                ("off_16", "..x...x...x...xx", "RRRRO")],
    "syncopated": [("syn1", "x..x..x...x..x..", "RR5RRO"), ("syn2", "x.....x...x.x...", "RRO5"),
                   ("syn3", "x..x...x..x...x.", "RORRR"), ("syn4", "..x..x....x..x..", "RR5R"),
                   ("syn5", "x..x..x.x..x..x.", "RRRORRR")],
    "octave": [("oct8", "x.x.x.x.x.x.x.x.", "RORORORO"), ("oct16", "x.xxx.xxx.xxx.xx", "ROORROORROORROOR")],
    "rolling16": [("roll", ".xxx.xxx.xxx.xxx", "RRRRRRRRRRRR"), ("roll5", ".xxx.xxx.xxx.xxx", "RRRRRR5RRRRO"),
                  ("gallop", ".xx..xx..xx..xx.", "RRRRRRRR")],
    "rumble": [("rumble", ".x...x...x...x..", "RRRR")],
    "root8": [("r8", "x.x.x.x.x.x.x.x.", "RRRRRRRA"), ("r8_push", "x.x.x.x.x.x.x.xx", "RRRRRRRRA"),
              ("r4", "x...x...x...x...", "RRRA"), ("r_syn", "x..x..x.x...x.x.", "RRRR5RA"),
              ("r8_5", "x.x.x.x.x.x.x.x.", "RRRR55RA")],
    "walking": [("walk", "x...x...x...x...", "R35A"), ("walk2", "x...x...x...x...", "R5OA")],
}


def _deg_pitch(deg: str, chord, nxt, key_pcs: list[int], center: int) -> int:
    """Pitch of a degree for a chord (in the bass register around `center`)."""
    root = in_range(chord.root, center - 7, center + 6, center)
    pcs = chord.pcs
    if deg == "R":
        return root
    if deg == "O":
        return root + 12
    if deg == "5":
        return root + 7
    if deg == "3":
        return root + ((pcs[1] - chord.root) % 12)
    if deg == "A":
        if nxt is None or nxt.root == chord.root:
            return root
        target = in_range(nxt.root, root - 6, root + 6, root)
        # Scale step towards the target when one exists, else a semitone.
        step = 1 if target > root else -1
        for d in (2, 1):
            cand = target - step * d
            if cand % 12 in key_pcs:
                return cand
        return target - step
    return root


def _variant(base: list[tuple[float, str]], var: int, bar_beats: float, sixteenth: float) -> list[tuple[float, str]]:
    """Phrase variant of a template bar: 1 = lift (last plain note to the octave / root + a 16th
    pickup on the fifth before the bar line), 2 = gap (the second-last note is left out)."""
    if var == 0 or len(base) < 2:
        return base
    out = list(base)
    if var == 2:
        del out[-2]
        return out
    k = max((i for i, (_, d) in enumerate(out) if d != "A"), default=len(out) - 1)
    out[k] = (out[k][0], "R" if out[k][1] == "O" else "O")
    pick_pos = bar_beats - sixteenth
    if all(abs(pos - pick_pos) > 1e-6 for pos, _ in out):
        out.append((pick_pos, "5"))
    return sorted(out)


def _template_bar(ctx: "Ctx", part: Part, bar: int, name: str, rhythm: str, degs: str, center: int, var: int = 0) -> None:
    """Write one bar from a template (rhythm scaled to the bar length), `var` = phrase variant."""
    p = ctx.params
    step = p.bar_beats / len(rhythm)
    base = [(i * step, "") for i, c in enumerate(rhythm) if c != "."]
    base = _variant([(pos, degs[j % len(degs)]) for j, (pos, _) in enumerate(base)], var, p.bar_beats, 0.25 * sub_scale(p.ts))
    deg_of = {round(pos, 6): d for pos, d in base}
    onsets, sig, hold = comp_onsets(ctx.chords, bar, list(deg_of), part.info.get("tie_push", True),
                                    ctx.is_on(part.id, bar - 1), ctx.is_on(part.id, bar + 1))
    key_pcs = scale_pcs(p.tonic, p.mode)
    evs = []
    for j, pos in enumerate(onsets):
        nxt_pos = onsets[j + 1] if j + 1 < len(onsets) else p.bar_beats
        chord = ctx.chords.at(bar, pos)
        nxt = ctx.chords.at(bar, nxt_pos) if nxt_pos < p.bar_beats else ctx.chords.at(bar + 1, 0.0)
        d = deg_of.get(round(pos, 6), "R")  # added hits (chord arrivals) play the root
        if d == "A" and nxt.root == chord.root:
            d = "R"
        pitch = _deg_pitch(d, chord, nxt, key_pcs, center)
        dur = max(0.1, (nxt_pos - pos) * part.info.get("legato", 0.8)) + hold.get(round(pos, 6), 0.0)
        evs.append(Ev(pos=pos, dur=dur, pitch=pitch, acc=ACCENT if pos == 0 else NORMAL))
    nxt_sym = ctx.chords.at(bar + 1, 0.0).symbol  # approach notes depend on the next bar's chord
    ph = f"{var}" if sig == "0" else f"{var}:{sig}"
    part.put(bar, evs, f"{name}@{ph}", ctx.pkey(bar, name, ph, f"{ctx.chords.bar_key(bar)}>{nxt_sym}|{center}"), period=1)


def _follow_kick(ctx: "Ctx", part: Part, bar: int, center: int, octave: int = 0, glide: bool = False,
                 extras: list[tuple[float, str]] | None = None, xph: int = 0) -> None:
    """Bass onsets on the kick onsets of the bar (shared rhythm), root notes; `extras` = the
    bass's own in-between notes [(pos, degree)] of this bar (phase `xph` of the track's figure)."""
    kick = ctx.parts.get("drums.kick")
    p = ctx.params
    if kick is None or bar not in kick.bars or not kick.bars[bar] or kick.rhythm[bar] is None:
        # Own pattern name: the band template has an "r4" with an approach note (RRRA); two patterns
        # with one name would share a base key while playing different pitches (label exactness).
        return _template_bar(ctx, part, bar, "r4_roots", "x...x...x...x...", "RRRR", center)
    kick_on = sorted({round(e.pos, 6) for e in kick.bars[bar]})
    deg_of = {round(pos, 6): d for pos, d in (extras or []) if round(pos, 6) not in kick_on and pos < p.bar_beats - 1e-6}
    onsets, sig, hold = comp_onsets(ctx.chords, bar, sorted(set(kick_on) | set(deg_of)), part.info.get("tie_push", True),
                                    ctx.is_on(part.id, bar - 1), ctx.is_on(part.id, bar + 1))
    key_pcs = scale_pcs(p.tonic, p.mode)
    evs = []
    for j, pos in enumerate(onsets):
        nxt = onsets[j + 1] if j + 1 < len(onsets) else p.bar_beats
        chord = ctx.chords.at(bar, pos)
        nxt_ch = ctx.chords.at(bar, nxt) if nxt < p.bar_beats else ctx.chords.at(bar + 1, 0.0)
        pitch = _deg_pitch(deg_of.get(round(pos, 6), "R"), chord, nxt_ch, key_pcs, center) + octave
        evs.append(Ev(pos=pos, dur=max(0.15, (nxt - pos) * (0.95 if glide else 0.7)) + hold.get(round(pos, 6), 0.0),
                      pitch=pitch, acc=ACCENT if pos == 0 else NORMAL))
    rk = f"follow:{kick.rhythm[bar]}"
    if deg_of or sig != "0":
        rk += f"~x{xph if deg_of else '-'}" + ("" if sig == "0" else sig)
    nxt_sym = ctx.chords.at(bar + 1, 0.0).symbol
    part.put(bar, evs, rk, ctx.pkey(bar, rk.split("@")[0], rk.split("@")[1], f"{ctx.chords.bar_key(bar)}>{nxt_sym}|{center + octave}"),
             period=kick.period[bar] or 1)
    if kick.dev[bar]:
        part.dev[bar].append("variation")


def _extras_figure(ctx: "Ctx", n_per_bar: list[int], weights: list[float]) -> list[list[tuple[float, str]]]:
    """A 2-bar figure of in-between bass notes: per bar [(pos, degree)] on off-beat 8ths and 16ths."""
    p = ctx.params
    rng = ctx.rng
    six = 0.25 * sub_scale(p.ts)
    slots = [k * six for k in range(int(round(p.bar_beats / six))) if k % 4 != 0]  # every 16th off the beat
    w = [2.0 if k % 2 == 0 else 1.0 for k in range(len(slots))]  # 8th off-beats twice as likely (index shift: see slots)
    fig = []
    for _ in range(2):
        n = int(pick(rng, n_per_bar, weights))
        pos = sorted({float(pick(rng, slots, w)) for _ in range(n)})
        fig.append([(q, str(pick(rng, ["5", "O", "R", "A"], [0.35, 0.3, 0.2, 0.15]))) for q in pos])
    return fig


def _808(ctx: "Ctx", part: Part, bar: int, center: int, glide_bars: set[int],
         extras: list[tuple[float, str]] | None = None, xph: int = 0) -> None:
    """Trap 808: long notes on kick hits (+ own notes); in chosen bars the last note glides up."""
    _follow_kick(ctx, part, bar, center, glide=True, extras=extras, xph=xph)
    if bar in glide_bars and bar in part.bars and part.bars[bar]:
        last = part.bars[bar][-1]
        part.deviate(bar, "variation", keep=lambda e: e is not last,
                     add=[Ev(pos=last.pos, dur=last.dur, pitch=last.pitch + pick(ctx.rng, [12, 7, 5, -2]),
                             acc=last.acc, tags=("glide",))])


def _long_notes(ctx: "Ctx", part: Part, bar: int, center: int, retrig: bool, name: str) -> None:
    """Reese / pad-like bass: one note per chord in the bar (optionally retriggered on 2.5)."""
    evs = []
    for pos, ln, span in ctx.chords.in_bar(bar):
        pitch = in_range(span.root, center - 7, center + 6, center)
        if retrig and ln >= 4 and pos == 0:
            evs.append(Ev(pos=0.0, dur=2.4, pitch=pitch, acc=ACCENT))
            evs.append(Ev(pos=2.5, dur=ln - 2.6, pitch=pitch, acc=NORMAL))
        else:
            evs.append(Ev(pos=pos, dur=ln * 0.98, pitch=pitch, acc=ACCENT if pos == 0 else NORMAL))
    part.put(bar, evs, f"{name}:{int(retrig)}@0", ctx.pkey(bar, f"{name}:{int(retrig)}", 0, f"{ctx.chords.bar_key(bar)}|{center}"))


def compose_bass(ctx: "Ctx", part: Part, style: str) -> None:
    """Write the bass part bar by bar."""
    p = ctx.params
    rng = ctx.rng
    if p.drum_style == "trap" and part.role == "bass":
        style = "808"
    if p.genre == "band" and style == "walking" and p.mode not in ("major", "mixolydian"):
        style = "root8"
    center = int(rng.integers(33, 41)) if part.role == "bass" else int(rng.integers(26, 33))
    part.info.update({"style": style, "legato": float(rng.uniform(0.55, 0.9))})
    if style in ("reese", "808"):
        part.info["legato"] = 0.95
    glide_bars = {b for b in range(ctx.n_bars) if chance(rng, 0.25)} if style == "808" else set()
    part.info["tie_push"] = chance(rng, 0.6)
    # Phrase variant of template lines: which bar of every `cycle` bars, and which variant.
    cycle = int(pick(rng, [2, 4, 8], [0.25, 0.55, 0.2]))
    var_kind = int(pick(rng, [1, 2, 0], [0.6, 0.25, 0.15]))
    part.info.update({"var_cycle": cycle, "var_kind": var_kind})
    # In-between notes of kick-following basses (hip-hop and 808 lines are busier than the kick).
    fig = None
    if style in ("follow_kick", "808"):
        px = {"hiphop": 0.85, "pop": 0.5}.get(p.genre, 0.3)
        if chance(rng, px):
            fig = _extras_figure(ctx, [1, 2, 3], [0.4, 0.4, 0.2]) if p.genre == "hiphop" else _extras_figure(ctx, [0, 1, 2], [0.3, 0.5, 0.2])
            part.info["extras"] = [[[q, d] for q, d in b] for b in fig]
    # Template per section family; chorus-like sections may switch.
    fam_tpl: dict[str, tuple[str, str, str]] = {}
    lib = TEMPLATES.get(style)
    for sec in ctx.sections:
        fam = "lift" if sec.kind in ("chorus", "drop") else "main"
        if lib and fam not in fam_tpl:
            if fam == "lift" and "main" in fam_tpl and chance(rng, 0.6):
                fam_tpl[fam] = fam_tpl["main"]
            else:
                fam_tpl[fam] = pick(rng, lib)
        if p.ts != (4, 4) and lib:
            fam_tpl[fam] = ("r_meter", "x" + "." * 5 + "x" + "." * 5 if p.ts == (6, 8) else "x...x...x...", "RR" if p.ts == (6, 8) else "R5O")
        for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
            if not ctx.on[part.id][bar]:
                continue
            i = bar - sec.start_bar
            if style in ("follow_kick", "dnb_sub"):
                _follow_kick(ctx, part, bar, center, extras=fig[i % 2] if fig else None, xph=i % 2)
            elif style == "sub_follow":
                _follow_kick(ctx, part, bar, center, octave=-12 if center > 34 else 0)
            elif style == "808":
                _808(ctx, part, bar, center, glide_bars, fig[i % 2] if fig else None, i % 2)
            elif style == "reese":
                _long_notes(ctx, part, bar, center, retrig=sec.kind == "drop", name="reese")
            else:
                name, rhythm, degs = fam_tpl[fam]
                _template_bar(ctx, part, bar, name, rhythm, degs, center, var=var_kind if i % cycle == cycle - 1 else 0)
