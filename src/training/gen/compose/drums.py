"""Drum parts: pattern choice per section, GMD performances for live kits,
fills at phrase ends, crashes, build-up snare rolls and trap hat rolls.

Every drum sound is its own Part (`drums.<role>`). Programmed kits use the
written library (`drums_lib.py`), live kits (band, some pop / boom bap) use
Groove MIDI Dataset loops with their human offsets and velocities.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose import gmd
from gen.compose.drums_lib import LIB, parse_bar
from gen.compose.part import ACCENT, GHOST, NORMAL, Ev, Part
from gen.compose.rand import chance, pick
from gen.compose.variation import expand_cycle, mutes, one_offs

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

# General-MIDI drum notes (used for MIDI export; renderers may ignore pitch).
GM = {"kick": 36, "snare": 38, "clap": 39, "rim": 37, "hat_closed": 42, "hat_open": 46, "ride": 51,
      "crash": 49, "tom_low": 45, "tom_mid": 47, "tom_high": 50, "shaker": 70, "perc": 64, "tambourine": 54}
DUR = {"hat_open": 0.5, "crash": 2.0, "ride": 0.5}

# Fill probability at the end of a bar before: section end, 16-, 8-, 4-bar phrase end.
FILL_P = {"band": (0.85, 0.6, 0.45, 0.2), "pop": (0.7, 0.5, 0.35, 0.12), "hiphop": (0.5, 0.3, 0.2, 0.08),
          "house": (0.6, 0.4, 0.25, 0.05), "techno": (0.5, 0.35, 0.2, 0.04), "dnb": (0.65, 0.45, 0.3, 0.08)}
# Crash probability at a section start / after a fill.
CRASH_P = {"band": (0.85, 0.6), "pop": (0.7, 0.5), "hiphop": (0.35, 0.2), "house": (0.6, 0.3),
           "techno": (0.4, 0.2), "dnb": (0.7, 0.4)}


def _ev(role: str, pos: float, acc: int, tags: tuple[str, ...] = (), vel: float | None = None,
        off: float | None = None) -> Ev:
    """Drum event helper."""
    return Ev(pos=pos, dur=DUR.get(role, 0.25), pitch=GM.get(role, 60), acc=acc, tags=tags, vel=vel, off=off)


def _part(ctx: "Ctx", role: str) -> Part:
    """Drum part of a role (created on demand)."""
    lid = f"drums.{role}"
    if lid not in ctx.parts:
        ctx.add_part(lid, role, oneshot=(role == "crash"))
    return ctx.parts[lid]


# ── Programmed kits ──────────────────────────────────────────────────────────


class _Slot:
    """A pattern in force for one role: name, bars, start bar (for the phase)."""

    def __init__(self, style: str, role: str, name: str, bars: list[str], start: int):
        self.style, self.role, self.name, self.bars, self.start = style, role, name, bars, start

    def key(self, bar: int) -> tuple[str, int, int]:
        """(base key, phase, period) at a bar."""
        ph = (bar - self.start) % len(self.bars)
        return f"{self.style}:{self.name}@{ph}", ph, len(self.bars)


def _choose(ctx: "Ctx", style: str, role: str, avoid: str | None = None) -> tuple[str, list[str]] | None:
    """Pick a library pattern for a role (weighted), optionally different from `avoid`."""
    lib = LIB.get(style, {}).get(role)
    if not lib:
        return None
    opts = [(n, w, b) for n, w, b in lib if n != avoid] or lib
    n, _, b = opts[int(ctx.rng.choice(len(opts), p=np.array([o[1] for o in opts]) / sum(o[1] for o in opts)))]
    return n, b


def _programmed(ctx: "Ctx") -> None:
    """Write all programmed drum parts bar by bar."""
    p = ctx.params
    roles = [lid.split(".", 1)[1] for lid in ctx.on if lid.startswith("drums.")]
    roles = [r for r in roles if r not in ("crash",) and not (r == "snare" and ctx.styles.get("drums.snare") == "roll")]
    # Pattern per role and "pattern family" (main / chorus-like / half-time).
    fam_slots: dict[tuple[str, str], _Slot] = {}
    clips: dict[tuple[str, str, str], list[str]] = {}

    def clip(style: str, role: str, name: str, bars: list[str]) -> list[str]:
        """The track's multi-bar clip of a library pattern (one per pattern name: equal base
        keys must mean equal content)."""
        k = (style, role, name)
        if k not in clips:
            clips[k] = expand_cycle(ctx.rng, role, bars, p.genre)
        return clips[k]

    for sec in ctx.sections:
        fam = "main"
        band = p.genre == "band"
        if sec.kind in ("chorus", "drop") and (band or chance(ctx.rng, 0.5)):
            fam = "lift"
        style = p.drum_style
        if "halftime" in sec.flags and "dnb_half" in LIB:
            style, fam = "dnb_half", "half"
        for role in roles:
            # Band (written kit): hi-hat keeps time in verses, the ride takes over in choruses.
            if band and role == "ride" and fam != "lift":
                continue
            if band and role == "hat_closed" and fam == "lift" and "ride" in roles:
                continue
            part = _part(ctx, role)
            k = (role, fam)
            if k not in fam_slots:
                base = fam_slots.get((role, "main"))
                got = _choose(ctx, style, role, avoid=base.name if base and fam == "lift" else None)
                if got is None:
                    got = _choose(ctx, p.drum_style, role)
                if got is None:
                    continue
                if fam == "lift" and base is not None and chance(ctx.rng, 0.5):
                    got = (base.name, base.bars)  # chorus keeps this role's pattern (and its clip)
                    fam_slots[k] = _Slot(base.style, role, got[0], got[1], sec.start_bar)
                else:  # 2 / 4 / 8-bar clip with written edits
                    fam_slots[k] = _Slot(style, role, got[0], clip(style, role, got[0], got[1]), sec.start_bar)
            slot = fam_slots[k]
            slot.start = sec.start_bar  # patterns restart at section starts
            for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
                # Occasional switch at a 16-bar boundary inside long sections.
                if bar > sec.start_bar and (bar - sec.start_bar) % 16 == 0 and chance(ctx.rng, 0.15) \
                        and role in ("hat_closed", "perc", "shaker", "ride", "rim", "hat_open"):
                    got = _choose(ctx, style, role, avoid=slot.name)
                    if got:
                        slot = _Slot(style, role, got[0], clip(style, role, got[0], got[1]), bar)
                        fam_slots[k] = slot
                if not ctx.on[part.id][bar]:
                    continue
                key, ph, per = slot.key(bar)
                evs = [_ev(role, pos, acc) for pos, acc in parse_bar(slot.bars[ph], p.bar_beats)]
                part.put(bar, evs, key, period=per)


# ── Live kits (GMD) ──────────────────────────────────────────────────────────


def _groove_bars(g: dict, bpb: int) -> list[dict[str, list[Ev]]]:
    """GMD groove -> per bar {role: [Ev]} (crash removed unless crash-riding)."""
    tpb = g["grid"]
    # GMD 'bpm' counts quarter notes; in 6/8 our counted beat is a dotted quarter (3 eighths).
    q_per_bar = g["ts"][0] * 4 / g["ts"][1]
    per_bar = int(round(q_per_bar * tpb))
    beat_scale = bpb / q_per_bar  # counted beats per quarter
    n_crash = sum(1 for h in g["hits"] if h[1] == "crash")
    bars: list[dict[str, list[Ev]]] = [dict() for _ in range(g["n_bars"])]
    for tat, role, off, vel in g["hits"]:
        if role == "crash" and n_crash <= g["n_bars"] * 2:
            continue
        b, k = divmod(int(tat), per_bar)
        if b >= len(bars):
            continue
        acc = GHOST if vel < 0.3 else ACCENT if vel >= 0.8 else NORMAL
        pos = k / tpb * beat_scale
        bars[b].setdefault(role, []).append(_ev(role, pos, acc, vel=float(vel), off=float(off) * beat_scale))
    return bars


def _live(ctx: "Ctx") -> bool:
    """Write the drum parts from GMD performances; False when GMD is unavailable."""
    p = ctx.params
    if not gmd.available():
        return False
    style = "band" if p.genre == "band" else "boombap" if p.drum_style == "boombap" else "pop"
    qbpm = p.bpm * (1.5 if p.ts == (6, 8) else 1.0)  # quarter-note tempo for the GMD match
    grooves: dict[str, dict] = {}
    used: set[str] = set()

    def get(fam: str) -> dict | None:
        if fam not in grooves:
            same_p = 0.15 if p.genre == "band" else 0.35
            if fam != "main" and chance(ctx.rng, same_p) and "main" in grooves:
                grooves[fam] = grooves["main"]
            else:
                # Band texture: hi-hat grooves in verses, ride / crash / open hat in choruses, ride in bridges.
                prefer = {"main": ("hat_closed",), "pre": ("hat_closed", "hat_open"),
                          "chorus": ("ride", "crash", "hat_open"), "bridge": ("ride",)}.get(fam, ()) \
                    if p.genre == "band" else ()
                g = gmd.pick_groove(ctx.rng, style, qbpm, p.ts, exclude=used, prefer=prefer,
                                    need_roles=("kick", "snare") if p.ts == (4, 4) else ("kick",))
                if g is None:
                    return None
                used.add(g["id"])
                grooves[fam] = g
        return grooves[fam]

    kit = ctx.on.get("drums.kick")
    if kit is None:
        return False
    for sec in ctx.sections:
        fam = {"chorus": "chorus", "drop": "chorus", "bridge": "bridge", "break": "bridge",
               "prechorus": "pre"}.get(sec.kind, "main")
        if "solo" in sec.flags:
            fam = "chorus"
        g = get(fam)
        if g is None:
            return False
        gbars = _groove_bars(g, p.bpb)
        roles = sorted({r for gb in gbars for r in gb})
        for bar in range(sec.start_bar, sec.start_bar + sec.n_bars):
            if not kit[bar]:
                continue
            ph = (bar - sec.start_bar) % len(gbars)
            # Every drum of the performed loop is part of the arrangement in every bar of the
            # section (a role resting in one bar of the loop is the loop's rhythm, not an exit).
            for role in roles:
                part = _part(ctx, role)
                ctx.on[part.id][bar] = True
                evs = gbars[ph].get(role, [])
                part.put(bar, [Ev(**vars(e)) for e in evs], f"gmd:{g['id']}@{ph}", period=len(gbars))
    ctx.meta_info["gmd_grooves"] = {k: v["id"] for k, v in grooves.items()}
    return True


# ── Fills, crashes, rolls ────────────────────────────────────────────────────


def _boundary_level(ctx: "Ctx", bar: int) -> int:
    """0 section end, 1 16-bar, 2 8-bar, 3 4-bar phrase end, -1 none (for the bar `bar`)."""
    nxt = bar + 1
    sec = ctx.section_of(bar)
    if nxt == sec.start_bar + sec.n_bars:
        return 0
    rel = nxt - sec.start_bar
    for lvl, n in ((1, 16), (2, 8), (3, 4)):
        if rel % n == 0:
            return lvl
    return -1


def _written_fill(ctx: "Ctx", bar: int, live: bool) -> bool:
    """Snare / tom / clap fill in the last 1-2 beats of `bar`; returns True if written."""
    p = ctx.params
    rng = ctx.rng
    beats = pick(rng, [1, 2], [0.6, 0.4]) if p.bpb >= 3 else 1
    start = p.bar_beats - beats
    step = 0.25 if p.bpm < 150 else 0.5
    kind = pick(rng, ["snare", "toms", "kick_snare"], [0.5, 0.3 if live else 0.0, 0.2])
    snare_role = "snare" if "drums.snare" in ctx.on and ctx.on["drums.snare"][bar] else "clap"
    if f"drums.{snare_role}" not in ctx.parts or bar not in ctx.parts[f"drums.{snare_role}"].bars:
        return False
    n = int(round(beats / step))
    adds: dict[str, list[Ev]] = {}
    toms = ["tom_high", "tom_mid", "tom_low"]
    for i in range(n):
        pos = start + i * step
        vel = 0.55 + 0.4 * i / max(1, n - 1)
        if kind == "toms":
            role = toms[min(2, i * 3 // n)]
        elif kind == "kick_snare" and i % 2 == 1:
            role = "kick"
        else:
            role = snare_role
        adds.setdefault(role, []).append(_ev(role, pos, ACCENT if i == n - 1 else NORMAL, vel=vel))
    # Time-keepers stop during the fill; the fill roles are replaced in the fill span.
    for lid, part in ctx.parts.items():
        if not lid.startswith("drums.") or bar not in part.bars or part.role == "crash":
            continue
        if part.role in adds or part.role in ("hat_closed", "hat_open", "ride", "shaker", "perc", "tambourine"):
            part.deviate(bar, "fill", keep=lambda e: e.pos < start - 1e-9, add=adds.pop(part.role, []))
    for role, evs in adds.items():  # roles silent in this bar (e.g. toms)
        part = _part(ctx, role)
        part.bars[bar] = []  # not arranged in this bar: the fill notes are a pure deviation
        part.deviate(bar, "fill", add=evs)
    return True


def _gmd_fill(ctx: "Ctx", bar: int) -> bool:
    """Replace the whole kit bar by a performed GMD fill bar."""
    p = ctx.params
    style = "band" if p.genre == "band" else "pop" if p.genre == "pop" else "boombap"
    g = gmd.pick_groove(ctx.rng, style, p.bpm * (1.5 if p.ts == (6, 8) else 1.0), p.ts, kind="fill", grid=None)
    if g is None or p.ts != (4, 4):
        return False
    gb = _groove_bars(dict(g, hits=[h for h in g["hits"] if h[1] != "crash"]), p.bpb)[0]
    for lid, part in list(ctx.parts.items()):
        if lid.startswith("drums.") and part.role != "crash" and bar in part.bars:
            part.deviate(bar, "fill", keep=lambda e: False, add=[Ev(**vars(e)) for e in gb.pop(part.role, [])])
    for role, evs in gb.items():
        part = _part(ctx, role)
        part.bars[bar] = []  # not arranged in this bar: the fill notes are a pure deviation
        part.deviate(bar, "fill", add=[Ev(**vars(e)) for e in evs])
    return True


def _edm_deviation(ctx: "Ctx", bar: int) -> bool:
    """Club fill: kick drop, clap / snare roll on the last beat, open-hat extra."""
    rng = ctx.rng
    p = ctx.params
    kind = pick(rng, ["kick_drop", "roll", "extra_hat"], [0.4, 0.45, 0.15])
    last = p.bar_beats - 1
    if kind == "kick_drop" and "drums.kick" in ctx.parts and bar in ctx.parts["drums.kick"].bars:
        ctx.parts["drums.kick"].deviate(bar, "omit", keep=lambda e: e.pos < last - 1e-9)
        return True
    if kind == "roll":
        for role in ("snare", "clap"):
            part = ctx.parts.get(f"drums.{role}")
            if part is not None and bar in part.bars:
                adds = [_ev(role, last + i * 0.25, NORMAL, vel=0.5 + 0.12 * i) for i in range(4)]
                part.deviate(bar, "fill", keep=lambda e: e.pos < last - 1e-9, add=adds)
                return True
    part = ctx.parts.get("drums.hat_open")
    if part is not None and bar in part.bars:
        pos = p.bar_beats - 0.5
        if not any(abs(e.pos - pos) < 1e-6 for e in part.bars[bar]):
            part.deviate(bar, "extra", add=[_ev("hat_open", pos, ACCENT)])
            return True
    return False


def _fills_and_crashes(ctx: "Ctx", live: bool) -> None:
    """Fills at phrase ends, crash on the following downbeat and at section starts."""
    g = ctx.params.genre
    fp = FILL_P[g]
    cp = CRASH_P[g]
    rng = ctx.rng
    crash_bars: set[int] = set()
    for sec in ctx.sections:
        if sec.kind in ("chorus", "drop", "verse", "groove", "bridge") and chance(rng, cp[0]):
            crash_bars.add(sec.start_bar)
    for bar in range(ctx.n_bars - 1):
        lvl = _boundary_level(ctx, bar)
        if lvl < 0 or not chance(rng, fp[lvl]):
            continue
        sec = ctx.section_of(bar)
        if sec.state == "buildup" and "build_roll" in sec.flags:
            continue  # the roll is the fill
        if not any(lid.startswith("drums.") and bar in p.bars for lid, p in ctx.parts.items()):
            continue
        if g in ("house", "techno", "dnb"):
            done = _edm_deviation(ctx, bar)
        elif live and chance(rng, 0.6):
            done = _gmd_fill(ctx, bar) or _written_fill(ctx, bar, live)
        else:
            done = _written_fill(ctx, bar, live)
        if done and chance(rng, cp[1]):
            crash_bars.add(bar + 1)
    if "drums.crash" not in ctx.on:
        return
    part = _part(ctx, "crash")
    for bar in sorted(crash_bars):
        if bar < ctx.n_bars and ctx.any_drums(bar):
            part.put(bar, [_ev("crash", 0.0, ACCENT, vel=0.85 if live else None)], "crash@0")


def _build_rolls(ctx: "Ctx") -> None:
    """Snare / clap roll through build-ups: density doubles every quarter of the build."""
    p = ctx.params
    for sec in ctx.sections:
        if sec.state != "buildup" or "build_roll" not in sec.flags:
            continue
        role = "snare" if "drums.snare" in ctx.on else "clap" if "drums.clap" in ctx.on else "snare"
        part = _part(ctx, role)
        n = sec.n_bars
        # Subdivision per bar: 1 (quarters) -> 0.5 -> 0.25 -> 0.125 over the build.
        steps = [1.0, 0.5, 0.25, 0.125] if p.bpm < 150 else [1.0, 0.5, 0.25, 0.25]
        if n <= 2:
            steps = steps[2:]
        for i in range(n):
            bar = sec.start_bar + i
            q = steps[min(len(steps) - 1, i * len(steps) // n)]
            cnt = int(round(p.bar_beats / q))
            evs = []
            for k in range(cnt):
                frac = (i + k / cnt) / n
                evs.append(_ev(role, k * q, NORMAL, tags=("roll",), vel=float(0.45 + 0.5 * frac)))
            # One pattern ("buildroll") whose density rises bar by bar (a gradual change, not switches).
            part.put(bar, evs, f"buildroll@{i}:{q:g}", period=n)
            ctx.on[part.id][bar] = True
            # Kick: optional 8th-note kicks in the last bar, then a full stop.
            kick = ctx.parts.get("drums.kick")
            if kick is not None and bar in kick.bars and i == n - 1 and chance(ctx.rng, 0.3):
                kick.deviate(bar, "omit", keep=lambda e: e.pos < p.bar_beats / 2)
        t0, t1 = ctx.grid.bar_start(sec.start_bar), ctx.grid.bar_end(sec.start_bar + n - 1)
        ctx.gradual(part.id, "density", "roll", t0, t1, 4.0 / steps[0], p.bar_beats / steps[-1])
        ctx.gradual(part.id, "dynamics", "velocity", t0, t1, 0.45, 0.95)


def _trap_rolls(ctx: "Ctx") -> None:
    """Trap hi-hat rolls: 32nd or 16th-triplet bursts replacing one beat's hats."""
    part = ctx.parts.get("drums.hat_closed")
    if part is None:
        return
    rng = ctx.rng
    for bar, evs in list(part.bars.items()):
        if not chance(rng, 0.35):
            continue
        beat = int(rng.integers(ctx.params.bpb))
        sub = pick(rng, [8, 6, 4], [0.5, 0.35, 0.15])  # notes per beat: 32nds, 16th triplets
        cnt = sub * pick(rng, [1, 1, 2]) if beat < ctx.params.bpb - 1 else sub
        span = cnt / sub
        adds = [_ev("hat_closed", beat + k / sub, NORMAL, vel=float(0.55 + 0.35 * k / max(1, cnt - 1)))
                for k in range(cnt)]
        part.deviate(bar, "roll", keep=lambda e, b=beat, s=span: not (b - 1e-9 <= e.pos < b + s - 1e-9), add=adds)


# ── Entry point ──────────────────────────────────────────────────────────────


def compose_drums(ctx: "Ctx") -> None:
    """All drum parts of the track."""
    live = False
    if ctx.params.live_drums and ctx.params.ts == (4, 4):
        # GMD 3/4 and 6/8 files are few and their bar phase is ambiguous (gmd/SOURCE.md):
        # other meters use the written patterns with human timing instead.
        live = _live(ctx)
    if not live:
        if ctx.params.genre == "band":  # GMD missing: written rock patterns, human timing
            ctx.params.drum_style = "band" if ctx.params.ts == (4, 4) else ctx.params.drum_style
        _programmed(ctx)
    ctx.meta_info["live_drums"] = live
    _build_rolls(ctx)
    if ctx.params.drum_style == "trap":
        _trap_rolls(ctx)
    _fills_and_crashes(ctx, live)
    mutes(ctx)  # hip-hop / pop: the beat drops out at phrase ends
    one_offs(ctx, _ev)  # single ghost notes / left-out hits in hats and percussion
    # Club percussion sits under the kit, never on top of the kick (level estimate).
    if ctx.params.genre in ("house", "techno", "dnb"):
        for role in ("perc", "rim"):
            if f"drums.{role}" in ctx.parts:
                ctx.parts[f"drums.{role}"].info["vel_scale"] = float(ctx.rng.uniform(0.62, 0.9))
