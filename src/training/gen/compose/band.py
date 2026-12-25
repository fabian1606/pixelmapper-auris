"""Rock / pop band template: explicit arrangement and band-specific parts.

Line-up: GMD drum kit (live), electric bass, rhythm guitar (constant strum
or clean arpeggio), a second distorted guitar (palm-muted 8ths in verses,
open power chords in choruses), a lead guitar (intro / outro riff, licks at
phrase ends, solo), optional piano or organ, lead vocal (+ chorus double).

Arrangement rules (what real rock songs do):
  intro    riff or strummed guitar; drums enter at the start or after the
           first phrase (with a fill into the entry)
  verse    drums (hi-hat groove), bass locked to the kick, rhythm guitar,
           keys sometimes, vocal; second verse a bit fuller
  pre      adds the second guitar (muted 8ths), keys
  chorus   everything: crash / ride groove, bass 8ths, open power chords,
           vocal double, lead licks at phrase ends, crashes on phrase starts
  bridge   different texture (clean arpeggio / half notes / ride)
  solo     lead guitar over the band, no vocal
  break    stripped (drums and / or bass out)
  outro    intro riff again, ending hit or ritardando (timeline)
  inst     (real forms) instrumental interlude: the intro riff over the full
           band, no vocal; instrumental verses / choruses drop the vocal
  buildup  (real forms, rare) like a pre-chorus
Dynamics build through the song via section energy (humanize scales
velocities with it in the band feel).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose.bass import _follow_kick, _template_bar
from gen.compose.drums import _ev as drum_ev
from gen.compose.form import SectionPlan
from gen.compose.harmony import comp_onsets
from gen.compose.keys import compose_keys, strum_bar, strum_clip, strum_pool
from gen.compose.melody import _melodic, compose_melody, double_of
from gen.compose.part import ACCENT, GHOST, NORMAL, Ev, Part, sub_scale
from gen.compose.rand import chance, pick, pick_weighted, tnormal
from gen.compose.roster import LayerSpec
from gen.compose.stagger import band_dynamics
from gen.compose.theory import guitar_voicing, in_range, scale_pcs

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# Intro / outro riffs: 16 steps per 4/4 bar, digit = pentatonic index above the chord root
# (0 root .. 4, 5 = octave), '-' = hold, '.' = rest. Written for this project.
RIFFS = ["0-0-3-0-4-0-3-2-", "0--3--4-0--3--2-", "0.03.0.4.03.5.4.", "3-2-0---0-2-3-0-",
         "0-0-0-2-3---2-0-", "0--0--3-4---3-2-", "5-4-3-2-0-------", "0-3-0-4-0-3-2-0-"]
PENT_MINOR = (0, 3, 5, 7, 10, 12)
PENT_MAJOR = (0, 2, 4, 7, 9, 12)
# Power-guitar rhythms (16 steps): verse = palm-muted, chorus = open.
POWER_VERSE = [("mute8", "x.x.x.x.x.x.x.x."), ("mute_gallop", "x.xxx.xxx.xxx.xx"), ("mute4", "x...x...x...x...")]
POWER_CHORUS = [("open8", "x.x.x.x.x.x.x.x."), ("drive", "x..x..x.x..x..x."), ("whole", "x..............."),
                ("half", "x.......x.......")]
# Clean arpeggio string orders over 8 eighths (string index in the voicing, low = 0).
ARP_ORDERS = [(0, 2, 3, 4, 5, 4, 3, 2), (0, 3, 4, 5, 3, 4, 5, 4), (0, 2, 4, 3, 1, 3, 4, 2), (0, 4, 3, 5, 2, 4, 3, 5)]


# ── Roster and arrangement ───────────────────────────────────────────────────


def band_roster(rng: np.random.Generator) -> list[tuple[LayerSpec, str]]:
    """Layers of a band track with their generator styles."""
    from gen.compose.roster import ROSTERS, P

    out: list[tuple[LayerSpec, str]] = []
    for spec in ROSTERS["band"]:
        if spec.id.startswith("drums."):
            if chance(rng, spec.exist):
                out.append((spec, "kit"))
    out.append((LayerSpec("bass.main", "bass", 1.0, P()), "band"))
    out.append((LayerSpec("guitar.rhythm", "guitar_strum", 1.0, P()), pick_weighted(rng, {"strum": 0.65, "clean_arp": 0.35})))
    if chance(rng, 0.75):
        out.append((LayerSpec("guitar.power", "guitar_riff", 1.0, P()), "power"))
    if chance(rng, 0.8):
        out.append((LayerSpec("guitar.lead", "guitar_riff", 1.0, P()), "lead"))
    keys = pick_weighted(rng, {"none": 0.4, "piano": 0.35, "organ": 0.25})
    if keys != "none":
        out.append((LayerSpec(f"keys.{keys}", keys, 1.0, P()), "piano_comp" if keys == "piano" else "pad"))
    out.append((LayerSpec("vocal.lead", "vocal", 1.0, P()), "vocal"))
    if chance(rng, 0.5):
        out.append((LayerSpec("vocal.double", "vocal", 1.0, P()), "double"))
    return out


def arrange_band(rng: np.random.Generator, sections: list[SectionPlan], roster: list[tuple[LayerSpec, str]],
                 log: list | None = None) -> dict[str, np.ndarray]:
    """Per-layer activity for the band template (rules in the module docstring). `log` (optional
    list) receives the line-up changes made inside sections (stagger.band_dynamics)."""
    n_bars = sum(s.n_bars for s in sections)
    ids = {sp.id for sp, _ in roster}
    on = {sp.id: np.zeros(n_bars, dtype=bool) for sp, _ in roster}
    intro_style = pick_weighted(rng, {"riff": 0.5, "strum": 0.3, "full": 0.2})
    if intro_style == "riff" and "guitar.lead" not in ids and "guitar.power" not in ids:
        intro_style = "strum"
    late_drums = chance(rng, 0.45)
    keys_verse = chance(rng, 0.7)
    power_verse = chance(rng, 0.35)
    lead_licks = chance(rng, 0.6)
    seen: dict[str, int] = {}

    def set_on(lid: str, a: int, b: int) -> None:
        if lid in on:
            on[lid][a:b] = True

    for sec in sections:
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        k = sec.kind
        seen[k] = seen.get(k, 0) + 1
        keys = [l for l in ids if l.startswith("keys.")]
        if k in ("intro", "outro"):
            if intro_style == "full":
                for lid in ("drums.kick", "bass.main", "guitar.rhythm", "guitar.power", *keys):
                    set_on(lid, a, b)
            else:
                main = "guitar.lead" if (intro_style == "riff" and "guitar.lead" in ids) else \
                    "guitar.power" if intro_style == "riff" else "guitar.rhythm"
                set_on(main, a, b)
                # Late drum entry only in the opening section (real forms can have several intro parts).
                d0 = a + min(sec.phrase_len, sec.n_bars // 2) if (late_drums and k == "intro" and sec.n_bars >= 8
                                                                    and a == 0) else a
                for lid in ("drums.kick", "bass.main"):
                    set_on(lid, d0, b)
                if intro_style == "riff":
                    set_on("guitar.rhythm", d0, b)
            if k == "outro" and chance(rng, 0.4):
                set_on("vocal.lead", a, b)
        elif k == "groove" and "inst" in sec.flags:
            # Instrumental interlude: the riff (lead or power guitar) over the full band.
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "guitar.lead", *keys):
                set_on(lid, a, b)
            if "guitar.lead" not in ids or power_verse:
                set_on("guitar.power", a, b)
        elif k in ("verse", "groove"):
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "vocal.lead"):
                set_on(lid, a, b)
            if keys_verse or seen[k] > 1:
                for lid in keys:
                    set_on(lid, a, b)
            if power_verse or (seen[k] > 1 and chance(rng, 0.5)):
                set_on("guitar.power", a, b)
        elif k in ("prechorus", "buildup"):
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "guitar.power", "vocal.lead", *keys):
                set_on(lid, a, b)
        elif k in ("chorus", "drop"):
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "guitar.power", "vocal.lead", "vocal.double", *keys):
                set_on(lid, a, b)
            if lead_licks:
                set_on("guitar.lead", a, b)
        elif k == "bridge" and "solo" in sec.flags:
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "guitar.lead", *keys):
                set_on(lid, a, b)
            if chance(rng, 0.6):
                set_on("guitar.power", a, b)
        elif k == "bridge":
            for lid in ("drums.kick", "bass.main", "guitar.rhythm", "vocal.lead", *keys):
                set_on(lid, a, b)
        elif k == "break":
            for lid in ("guitar.rhythm", "vocal.lead", *keys):
                set_on(lid, a, b)
            if chance(rng, 0.5):
                set_on("bass.main", a, b)
            if chance(rng, 0.4):
                set_on("drums.kick", a, b)
        if "inst" in sec.flags:  # instrumental verse / chorus / solo: the vocal rests
            for lid in ("vocal.lead", "vocal.double"):
                if lid in on:
                    on[lid][a:b] = False
        if "quiet" in sec.flags and "guitar.power" in on:  # quiet verse / chorus: no distorted guitar
            on["guitar.power"][a:b] = False
        if "drums.kick" in on and not on["drums.kick"][a:b].any() and k not in ("break", "intro", "outro"):
            set_on("drums.kick", a, b)
    # Line-up changes inside sections (instruments resting for half a verse, stops, late entries).
    done = band_dynamics(rng, sections, on)
    if log is not None:
        log.extend(done)
    # The live kit switches as a whole.
    kit = on.get("drums.kick")
    if kit is not None:
        chorus = np.zeros(n_bars, dtype=bool)
        for sec in sections:
            if sec.kind in ("chorus", "drop"):
                chorus[sec.start_bar:sec.start_bar + sec.n_bars] = True
        for sp, _ in roster:
            if sp.id.startswith("drums.") and not sp.oneshot:
                # Tambourine is a chorus-only overdub; everything else follows the kit.
                on[sp.id] = kit & chorus if sp.role == "tambourine" else kit.copy()
    return on


# ── Guitars ──────────────────────────────────────────────────────────────────


def _content(evs: list[Ev]) -> str:
    """Pitch content string of a bar."""
    return ",".join(f"{e.pos:g}:{e.pitch}" for e in sorted(evs, key=lambda e: (e.pos, e.pitch)))


def _fam(sec: SectionPlan) -> str:
    """Section family for pattern choice."""
    if "solo" in sec.flags:
        return "solo"
    if sec.name == "inst":  # instrumental interlude of a real form: intro material (riff)
        return "intro"
    return {"chorus": "chorus", "drop": "chorus", "prechorus": "pre", "buildup": "pre", "bridge": "bridge", "break": "break",
            "intro": "intro", "outro": "intro"}.get(sec.kind, "verse")


def _rhythm_guitar(ctx: "Ctx", part: Part, style: str) -> None:
    """Constant strumming (same rhythm over changing chords) or a clean arpeggio."""
    p = ctx.params
    rng = ctx.rng
    fret = int(rng.integers(1, 8))
    strum_ms = tnormal(rng, 22.0, 6.0, 10.0, 40.0)
    part.info["tie_push"] = chance(rng, 0.6)
    main = pick(rng, strum_pool(p.bpm))
    chorus = main if chance(rng, 0.75) else pick(rng, strum_pool(p.bpm))
    order = pick(rng, ARP_ORDERS)
    soft = ("whole", "D...............")
    arp_to_strum = chance(rng, 0.6)  # clean pickers often switch to strumming in choruses
    clips: dict[str, list[str]] = {}  # bar-to-bar variations of each strum pattern
    for sec in ctx.sections:
        fam = _fam(sec)
        mode = style
        if style == "clean_arp" and fam in ("chorus", "solo") and arp_to_strum:
            mode = "strum"
        name, rhythm = (chorus if fam in ("chorus", "solo") else soft if fam == "break" else main)
        if p.ts != (4, 4):
            name, rhythm = "meter", "D...D.U.D.U." if p.ts == (3, 4) else "D.D.U.D.D.U."
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            if mode == "clean_arp":
                eighth = 0.5 * sub_scale(p.ts)
                n = int(round(p.bar_beats / eighth))
                evs = []
                for k in range(n):
                    pos = k * eighth
                    span = ctx.chords.at(bar, pos)
                    strings = guitar_voicing(span.root, span.quality, fret)
                    pitch = strings[order[k % len(order)] % len(strings)]
                    evs.append(Ev(pos=pos, dur=1.5, pitch=pitch, acc=ACCENT if k == 0 else NORMAL, tags=("pick",)))
                rk, sig = "clean_arp", "0"
            else:
                if name not in clips:
                    clips[name] = strum_clip(rng, rhythm) if p.ts == (4, 4) else [rhythm]
                ph = i % len(clips[name])
                evs, sig = strum_bar(ctx, part, bar, clips[name][ph], fret, strum_ms)
                rk, sig = f"strum:{name}", f"{ph}" if sig == "0" else f"{ph}:{sig}"
            part.put(bar, evs, f"{rk}@{sig}", ctx.pkey(bar, rk, sig, _content(evs)))
    part.info.update({"style": style, "strum_ms": strum_ms, "fret": fret})


def _power_guitar(ctx: "Ctx", part: Part) -> None:
    """Distorted second guitar: palm-muted 8ths in verses, open power chords in choruses."""
    p = ctx.params
    rng = ctx.rng
    verse = pick(rng, POWER_VERSE)
    chorus = pick(rng, POWER_CHORUS[:2]) if chance(rng, 0.7) else pick(rng, POWER_CHORUS)
    part.info["tie_push"] = chance(rng, 0.7)
    for sec in ctx.sections:
        fam = _fam(sec)
        muted = fam in ("verse", "pre", "bridge")
        name, rhythm = verse if muted else chorus
        if p.ts != (4, 4):
            name, rhythm = "meter", "x.x.x.x.x.x."
        step = p.bar_beats / len(rhythm)
        base = [i * step for i, c in enumerate(rhythm) if c == "x"]
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            evs = []
            # The power chords follow the chord placement: pushed chords are hit and held.
            ons, sig, hold = comp_onsets(ctx.chords, bar, base, part.info["tie_push"],
                                         ctx.is_on(part.id, bar - 1), ctx.is_on(part.id, bar + 1))
            for j, pos in enumerate(ons):
                nxt = ons[j + 1] if j + 1 < len(ons) else p.bar_beats
                span = ctx.chords.at(bar, pos)
                for cpos, _, _ in ctx.chords.in_bar(bar):
                    if pos < cpos < nxt:
                        nxt = cpos
                root = in_range(span.root, 40, 51, 45)
                dur = (0.22 if muted else max(0.2, (nxt - pos) * 0.92)) + hold.get(round(pos, 6), 0.0)
                acc = ACCENT if abs(pos % 1.0) < 1e-6 or round(pos, 6) in hold else NORMAL
                for iv in (0, 7, 12):
                    evs.append(Ev(pos=pos, dur=dur, pitch=root + iv, acc=acc, tags=("mute",) if muted else ()))
            rk = f"power:{name}"
            part.put(bar, evs, f"{rk}@{sig}", ctx.pkey(bar, rk, sig, _content(evs)))
    part.info.update({"style": "power", "verse": verse[0], "chorus": chorus[0]})


def _pent(ctx: "Ctx") -> tuple[int, ...]:
    """Pentatonic used by riffs and licks (minor for minor / mixolydian, else 50/50)."""
    if ctx.params.mode in ("minor", "dorian", "mixolydian", "phrygian"):
        return PENT_MINOR
    return PENT_MAJOR if ctx.meta_info.setdefault("band_major_pent", chance(ctx.rng, 0.5)) else PENT_MINOR


def _riff_bar(ctx: "Ctx", bar: int, riff: str, pent: tuple[int, ...]) -> list[Ev]:
    """One bar of the riff, transposed to the chord at each note."""
    p = ctx.params
    step = p.bar_beats / len(riff)
    evs = []
    i = 0
    while i < len(riff):
        c = riff[i]
        if c.isdigit():
            j = i + 1
            while j < len(riff) and riff[j] == "-":
                j += 1
            pos = i * step
            span = ctx.chords.at(bar, pos)
            root = in_range(span.root, 45, 56, 50)
            evs.append(Ev(pos=pos, dur=(j - i) * step * 0.9, pitch=root + pent[int(c)],
                          acc=ACCENT if abs(pos % 2.0) < 1e-6 else NORMAL))
            i = j
        else:
            i += 1
    return evs


def _lick(rng: np.random.Generator, bar_beats: float, scale: float = 1.0) -> list[tuple[float, float, int]]:
    """A short lead-guitar lick in the last ~2 beats of a bar: [(pos, dur, scale step)]."""
    n = int(rng.integers(3, 7))
    step = pick(rng, [0.25, 0.5], [0.6, 0.4]) * scale
    start = bar_beats - n * step
    deg = int(rng.integers(3, 6))
    out = []
    for k in range(n):
        out.append((start + k * step, step * 0.9 if k < n - 1 else step * 1.8, deg))
        deg += int(rng.choice([-1, -1, 1, -2, 2]))
    return out


def _lead_guitar(ctx: "Ctx", part: Part) -> None:
    """Riff in intro / outro, licks at phrase ends (where the vocal holds), solo sections."""
    p = ctx.params
    rng = ctx.rng
    pent = _pent(ctx)
    riff = pick(rng, RIFFS) if p.ts == (4, 4) else "0-----3-----"
    licks: dict[str, list[tuple[float, float, int]]] = {}
    solo_bars = {b for s in ctx.sections if "solo" in s.flags for b in range(s.start_bar, s.start_bar + s.n_bars)}
    if solo_bars:
        _melodic(ctx, part, "solo", mask={b: b in solo_bars for b in range(ctx.n_bars)})
    scale = sorted(scale_pcs(p.tonic, p.mode))
    ext = [o * 12 + pc for o in range(4, 7) for pc in scale]
    for sec in ctx.sections:
        fam = _fam(sec)
        if fam == "solo":
            continue
        key = f"{sec.kind}:{sec.harm}"
        if key not in licks:
            licks[key] = _lick(rng, p.bar_beats, sub_scale(p.ts))
        L = sec.phrase_len
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            if fam == "intro":
                evs = _riff_bar(ctx, bar, riff, pent)
                part.put(bar, evs, "riff@0", ctx.pkey(bar, "riff", 0, _content(evs)))
                continue
            evs = []
            if i % L == L - 1:  # lick in the phrase-final bar
                for pos, dur, deg in licks[key]:
                    pitch = ext[int(np.clip(deg + 7, 0, len(ext) - 1))]
                    evs.append(Ev(pos=pos, dur=dur, pitch=pitch, acc=NORMAL))
                if evs:  # end on a chord tone
                    last = evs[-1]
                    pcs = ctx.chords.at(bar, last.pos).pcs
                    last.pitch = min((q for q in range(last.pitch - 6, last.pitch + 7) if q % 12 in pcs),
                                     key=lambda q: abs(q - last.pitch))
            part.put(bar, evs, f"licks:{key}:{L}@{i % L}", ctx.pkey(bar, f"licks:{key}:{L}", i % L, _content(evs)), period=L)
    part.info.update({"style": "lead", "riff": riff})


# ── Bass ─────────────────────────────────────────────────────────────────────


def _band_bass(ctx: "Ctx", part: Part) -> None:
    """Verse: locked to the kick (or roots on beats); chorus: driving 8ths with kick accents."""
    p = ctx.params
    rng = ctx.rng
    center = int(rng.integers(33, 41))
    part.info.update({"style": "band", "legato": float(rng.uniform(0.6, 0.85)), "tie_push": chance(rng, 0.6)})
    cycle = int(pick(rng, [2, 4, 8], [0.2, 0.6, 0.2]))  # phrase variant of the line every `cycle` bars
    var_kind = int(pick(rng, [1, 2, 0], [0.6, 0.25, 0.15]))
    verse = pick_weighted(rng, {"follow": 0.55, "r4": 0.25, "r_syn": 0.2})
    chorus = pick_weighted(rng, {"r8": 0.7, "r8_push": 0.15, "follow": 0.15})
    tpl = {"r4": ("r4", "x...x...x...x...", "RRRA"), "r_syn": ("r_syn", "x..x..x.x...x.x.", "RRRR5RA"),
           "r8": ("r8", "x.x.x.x.x.x.x.x.", "RRRRRRRA"), "r8_push": ("r8_push", "x.x.x.x.x.x.x.xx", "RRRRRRRRA"),
           "half": ("half", "x.......x.......", "R5")}
    if p.ts != (4, 4):
        tpl = {k: ("r_meter", "x.....x....." if p.ts == (6, 8) else "x...x...x...", "RR" if p.ts == (6, 8) else "R5O")
               for k in tpl}
    for sec in ctx.sections:
        fam = _fam(sec)
        style = chorus if fam in ("chorus", "solo") else "half" if fam in ("bridge", "break") and chance(rng, 0.5) \
            else verse
        for i in range(sec.n_bars):
            bar = sec.start_bar + i
            if not ctx.on[part.id][bar]:
                continue
            if style == "follow":
                _follow_kick(ctx, part, bar, center)
            else:
                name, rhythm, degs = tpl.get(style, tpl["r8"])
                _template_bar(ctx, part, bar, name, rhythm, degs, center, var=var_kind if i % cycle == cycle - 1 else 0)
                # Lock to the drummer: accent the 8ths that coincide with a kick.
                kick = ctx.parts.get("drums.kick")
                kpos = {round(e.pos, 3) for e in kick.bars.get(bar, [])} if kick else set()
                for e in part.bars.get(bar, []):
                    e.acc = ACCENT if round(e.pos, 3) in kpos else (NORMAL if abs(e.pos % 1.0) < 1e-6 else GHOST)
    part.info.update({"verse": verse, "chorus": chorus})


# ── Drums extras ─────────────────────────────────────────────────────────────


def _chorus_crashes(ctx: "Ctx") -> None:
    """Crash on the first downbeat of chorus phrases (the band lifts every phrase)."""
    crash = ctx.parts.get("drums.crash")
    if crash is None:
        return
    for sec in ctx.sections:
        if _fam(sec) != "chorus":
            continue
        for i in range(0, sec.n_bars, sec.phrase_len):
            bar = sec.start_bar + i
            if bar not in crash.bars and ctx.any_drums(bar) and (i == 0 or chance(ctx.rng, 0.6)):
                crash.put(bar, [drum_ev("crash", 0.0, ACCENT, vel=float(tnormal(ctx.rng, 0.85, 0.06, 0.6, 1.0)))], "crash@0")


# ── Entry ────────────────────────────────────────────────────────────────────


def compose_band(ctx: "Ctx") -> None:
    """All non-drum parts of a band track (drums are written before by drums.py)."""
    _chorus_crashes(ctx)
    if "bass.main" in ctx.parts:
        _band_bass(ctx, ctx.parts["bass.main"])
    if "guitar.rhythm" in ctx.parts:
        _rhythm_guitar(ctx, ctx.parts["guitar.rhythm"], ctx.styles.get("guitar.rhythm", "strum"))
    if "guitar.power" in ctx.parts:
        _power_guitar(ctx, ctx.parts["guitar.power"])
    if "guitar.lead" in ctx.parts:
        _lead_guitar(ctx, ctx.parts["guitar.lead"])
    for lid in [l for l in ctx.parts if l.startswith("keys.")]:
        compose_keys(ctx, ctx.parts[lid], ctx.styles.get(lid, "piano_comp"))
    if "vocal.lead" in ctx.parts:
        compose_melody(ctx, ctx.parts["vocal.lead"], "vocal")
    if "vocal.double" in ctx.parts and "vocal.lead" in ctx.parts:
        double_of(ctx, ctx.parts["vocal.double"], ctx.parts["vocal.lead"])
