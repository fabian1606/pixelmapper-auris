"""Building blocks of the tension devices (tension.py): what a device does to the notes.

Every tool works on the planned events of `ctx.parts` (after all generators ran, before the
humaniser), keeps the label bookkeeping exact and returns the ids of the layers it changed
(empty list = nothing done, the caller then registers no device):

  crescendo      velocities of existing notes rise over a span          -> gradual `velocity`
  cut            everything after a position in a bar is silent          -> deviation `omit`
  strip          layers leave the arrangement for some bars              -> layer_leave / layer_enter
  swell          a layer holds its chord and fades in                    -> gradual `gain_db`
  filter_ramp    low-pass opening (or closing) over a span               -> gradual `cutoff`
  riser          a riser / reverse-swell one-shot                        -> gradual `riser` / `sweep`
  bass_climb     the bass walks up into the next chord                   -> deviation + gradual `register`
  vocal_climb    the vocal line is sequenced upwards bar by bar          -> deviation + gradual `register`
  slide_808      the 808 slides up in the last beat                      -> deviation + gradual `register`
  key_lift       everything pitched moves up k semitones from a bar on   -> event `key_change`

Spans are bars `[b0, b1)`; `t_end` (seconds) lets the material stop before the bar line `b1`
(a stop follows). Velocity ramps scale what the generators wrote, so accents and ghost notes
keep their relation.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from gen.compose.fx import _oneshot
from gen.compose.humanize import BASE_VEL
from gen.compose.part import ACCENT, NORMAL, Ev, Part, sub_scale
from gen.compose.theory import key_name, nearest_pitch, scale_pcs

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

EPS = 1e-9


# ── Lookups ──────────────────────────────────────────────────────────────────


def drums_at(ctx: "Ctx", b0: int, b1: int) -> list[str]:
    """Drum layers (no crash) with notes somewhere in bars [b0, b1)."""
    return [lid for lid, p in ctx.parts.items() if lid.startswith("drums.") and p.role != "crash"
            and any(p.bars.get(b) for b in range(b0, b1))]


def pitched_at(ctx: "Ctx", b0: int, b1: int, vocals: bool = True) -> list[str]:
    """Pitched layers with notes somewhere in bars [b0, b1)."""
    return [lid for lid, p in ctx.parts.items() if p.pitched and (vocals or not lid.startswith("vocal."))
            and any(p.bars.get(b) for b in range(b0, b1))]


def _base_vel(part: Part, e: Ev) -> float:
    """Velocity the humaniser would start from (explicit, or from the accent class)."""
    return e.vel if e.vel is not None else BASE_VEL[e.acc] * part.info.get("vel_scale", 1.0)


def _trim(ctx: "Ctx", part: Part, bar: int, pos: float) -> bool:
    """Shorten notes of the two bars before (and of) `bar` that would ring past `pos`."""
    bb = ctx.params.bar_beats
    hit = False
    for b in (bar - 2, bar - 1, bar):
        evs = part.bars.get(b)
        if not evs:
            continue
        out = []
        for e in evs:
            start = (b - bar) * bb + e.pos
            if start < pos - EPS and start + e.dur > pos + EPS:
                e = replace(e, dur=max(0.05, pos - start))
                hit = True
            out.append(e)
        part.bars[b] = out
    return hit


# ── Dynamics ─────────────────────────────────────────────────────────────────


def crescendo(ctx: "Ctx", did: int, lids: list[str], b0: int, b1: int, lo: float, hi: float,
              t_end: float | None = None) -> list[str]:
    """Scale the velocities of existing notes from `lo` to `hi` (factors) over bars [b0, b1)."""
    g = ctx.grid
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    bb = ctx.params.bar_beats
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        bars = [b for b in range(b0, b1) if part.bars.get(b)]
        if not bars or not ctx.can_ramp(lid, "velocity", t0, t1):
            continue
        for b in bars:
            part.bars[b] = [replace(e, vel=float(min(1.0, _base_vel(part, e) * (lo + (hi - lo) * ((b - b0) + e.pos / bb) / (b1 - b0)))))
                            for e in part.bars[b]]
        # from / to: typical note velocity at the start and the end (0.7 = a normal hit).
        ctx.gradual(lid, "dynamics", "velocity", t0, t1, round(0.7 * lo, 3), round(min(1.0, 0.7 * hi), 3), device=did)
        done.append(lid)
    return done


def cut(ctx: "Ctx", lids: list[str], bar: int, pos: float) -> list[str]:
    """Silence from `pos` in `bar` to the bar line: onsets are dropped (deviation `omit`), notes
    ringing into the hole are shortened."""
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        rang = _trim(ctx, part, bar, pos) if part.pitched else False
        evs = part.bars.get(bar)
        if evs and any(e.pos >= pos - EPS for e in evs):
            part.deviate(bar, "omit", keep=lambda e: e.pos < pos - EPS)
            for kind in ("fill", "roll"):  # a fill whose notes are all gone is no fill any more
                if kind in part.dev[bar] and not any(kind in e.tags for e in part.bars[bar]):
                    part.dev[bar].remove(kind)
            done.append(lid)
        elif rang:
            done.append(lid)
    return done


def strip(ctx: "Ctx", lids: list[str], b0: int, b1: int) -> list[str]:
    """The layers leave the arrangement for bars [b0, b1) (and come back afterwards). Nothing
    happens when no other layer would be left playing in these bars."""
    if not any(p.bars.get(b) for lid, p in ctx.parts.items() if lid not in lids and not lid.startswith("fx.")
               for b in range(b0, b1)):
        return []
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        if not any(b in part.bars for b in range(b0, b1)):
            continue
        for b in range(b0, b1):
            part.clear(b)
            ctx.on[lid][b] = False
        if part.pitched:
            _trim(ctx, part, b0, 0.0)
        done.append(lid)
    return done


def swell(ctx: "Ctx", did: int, lid: str, b0: int, b1: int, from_db: float, t_end: float | None = None) -> list[str]:
    """The layer strikes its chord once per bar, lets it ring and fades in from `from_db`."""
    part = ctx.parts[lid]
    g = ctx.grid
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    bars = [b for b in range(b0, b1) if part.bars.get(b)]
    if not bars or not ctx.can_ramp(lid, "gain_db", t0, t1 + 0.01):
        return []
    bb = ctx.params.bar_beats
    for b in bars:
        first = min(e.pos for e in part.bars[b])
        if any(e.pos > first + EPS for e in part.bars[b]):
            part.deviate(b, "variation", keep=lambda e, f=first: e.pos <= f + EPS)
        part.bars[b] = [replace(e, dur=max(e.dur, (bb - e.pos) * 0.98)) for e in part.bars[b]]
    ctx.gradual(lid, "dynamics", "gain_db", t0, t1, from_db, 1.5, reset_at=t1, device=did)
    return [lid]


# ── Timbre and effects ───────────────────────────────────────────────────────


def filter_ramp(ctx: "Ctx", did: int, lids: list[str], b0: int, b1: int, v0: float, v1: float,
                t_end: float | None = None) -> list[str]:
    """Low-pass ramp v0 -> v1 over bars [b0, b1) on every given layer; fully open again after it."""
    g = ctx.grid
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        if any(part.bars.get(b) for b in range(b0, b1)) and ctx.gradual(lid, "timbre", "cutoff", t0, t1, v0, v1, reset_at=t1,
                                                                        device=did):
            done.append(lid)
    return done


def riser(ctx: "Ctx", did: int, b0: int, b1: int, lid: str = "fx.riser") -> list[str]:
    """A riser (fx.riser) or reverse swell (fx.sweep) one-shot over bars [b0, b1)."""
    g = ctx.grid
    param = "riser" if lid == "fx.riser" else "sweep"
    t0, t1 = g.bar_start(b0), g.bar_start(b1)
    part = ctx.parts.get(lid)
    if part is None or any(b in part.bars for b in range(b0, b1)) or not ctx.can_ramp(lid, param, t0, t1):
        return []
    _oneshot(ctx, lid, b0, 0.0, (b1 - b0) * ctx.params.bar_beats, tag=param)
    ctx.gradual(lid, "timbre", param, t0, t1, 0.0, 1.0, device=did)
    return [lid]


# ── Pitch ────────────────────────────────────────────────────────────────────


def _scale(ctx: "Ctx", lo: int, hi: int) -> list[int]:
    """MIDI pitches of the key's scale in [lo, hi]."""
    pcs = set(scale_pcs(ctx.params.tonic, ctx.params.mode))
    return [q for q in range(lo, hi + 1) if q % 12 in pcs]


def bass_climb(ctx: "Ctx", did: int, lid: str, b0: int, b1: int, t_end: float | None = None) -> list[str]:
    """The bass leaves its line and walks up four scale steps in 8ths into the root of the chord
    at bar `b1` (the pre-chorus walk-up)."""
    part = ctx.parts[lid]
    p = ctx.params
    g = ctx.grid
    bars = list(range(b0, b1))
    if not all(part.bars.get(b) for b in bars) or b1 >= ctx.n_bars:
        return []
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    if not ctx.can_ramp(lid, "register", t0, t1):
        return []
    here = int(np.median([e.pitch for e in part.bars[b0]]))
    target = nearest_pitch(ctx.chords.at(b1, 0.0).root, here + 4)
    tones = [q for q in _scale(ctx, target - 12, target - 1)][-4:]
    if len(tones) < 4:
        return []
    eighth = 0.5 * sub_scale(p.ts)
    span = len(bars) * p.bar_beats
    for b in bars:
        evs = []
        for k in range(int(round(p.bar_beats / eighth))):
            pos = k * eighth
            idx = min(3, int(((b - b0) * p.bar_beats + pos) / span * 4 + EPS))
            first = k == 0 or min(3, int(((b - b0) * p.bar_beats + pos - eighth) / span * 4 + EPS)) != idx
            evs.append(Ev(pos=pos, dur=eighth * 0.9, pitch=tones[idx], acc=ACCENT if first else NORMAL))
        part.deviate(b, "variation", keep=lambda e: False, add=evs)
    ctx.gradual(lid, "pitch", "register", t0, t1, float(tones[0]), float(target), device=did)
    return [lid]


def vocal_climb(ctx: "Ctx", did: int, lids: list[str], b0: int, b1: int, steps: int, top: int,
                t_end: float | None = None) -> list[str]:
    """Sequence the sung line upwards: bar j of the span is moved up by a growing number of scale
    steps (`steps` in the last bar), never above `top`. A double follows its lead."""
    g = ctx.grid
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    n = b1 - b0
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        if not ctx.can_ramp(lid, "register", t0, t1):
            continue
        scale = _scale(ctx, 36, 108)
        before, after = [], []
        for j, b in enumerate(range(b0, b1)):
            evs = part.bars.get(b)
            shift = int(round((j + 1) * steps / n))
            if not evs or shift == 0:
                continue
            new = []
            for e in evs:
                i = int(np.argmin([abs(q - e.pitch) for q in scale]))
                q = scale[min(len(scale) - 1, i + shift)]
                while q > top + (12 if lid != lids[0] else 0):
                    q -= 12  # (a double an octave above its lead has its own ceiling)
                new.append(replace(e, pitch=q))
            before += [e.pitch for e in evs]
            after += [e.pitch for e in new]
            part.deviate(b, "variation", keep=lambda e: False, add=new)
        if after and np.mean(after) > np.mean(before) + 0.5:
            ctx.gradual(lid, "pitch", "register", t0, t1, round(float(np.mean(before)), 2), round(float(np.max(after)), 2),
                        device=did)
            done.append(lid)
    return done


def slide_808(ctx: "Ctx", did: int, lid: str, bar: int, interval: int) -> list[str]:
    """The last half beat of the bar: the bass jumps up `interval` semitones, tied to the note
    before (mono 808 presets glide between tied notes: an upward slide)."""
    part = ctx.parts[lid]
    p = ctx.params
    evs = part.bars.get(bar)
    pos = p.bar_beats - 0.5
    if not evs or not any(e.pos < pos - EPS for e in evs):
        return []
    g = ctx.grid
    prev = max((e for e in evs if e.pos < pos - EPS), key=lambda e: e.pos)
    t0, t1 = g.t(bar, max(prev.pos, p.bar_beats - 1.0)), g.bar_start(bar + 1)  # labelled over the last beat
    if not ctx.can_ramp(lid, "register", t0, t1):
        return []
    tied = replace(prev, dur=pos - prev.pos + 0.1)  # overlap = legato
    part.deviate(bar, "variation", keep=lambda e: e.pos < pos - EPS and e is not prev,
                 add=[tied, Ev(pos=pos, dur=0.48, pitch=prev.pitch + interval, acc=NORMAL, tags=("glide",))])
    ctx.gradual(lid, "pitch", "register", t0, t1, float(prev.pitch), float(prev.pitch + interval), device=did)
    return [lid]


def key_lift(ctx: "Ctx", bar: int, k: int) -> None:
    """From `bar` on every pitched note and every chord is `k` semitones higher (the key change
    into a last chorus). Pitch base keys get the suffix `^+k`: the notes of a pattern differ."""
    for part in ctx.parts.values():
        if not part.pitched:
            continue
        for b in range(bar, ctx.n_bars):
            if b in part.bars:
                part.bars[b] = [replace(e, pitch=e.pitch + k) for e in part.bars[b]]
            key = part.pitch[b]
            if key is not None:
                name, _, rest = key.partition("@")
                part.pitch[b] = f"{name}^{k:+d}@{rest}"
    for sp in ctx.chords.spans:
        if sp.beat >= bar * ctx.params.bpb - EPS:
            sp.root = (sp.root + k) % 12
    tonic = (ctx.params.tonic + k) % 12
    ctx.events.append({"t": ctx.grid.bar_start(bar), "type": "key_change", "bar": bar, "semitones": k, "tonic": tonic,
                       "name": key_name(tonic, ctx.params.mode)})
    ctx.meta_info["key_lift"] = {"bar": bar, "semitones": k}
