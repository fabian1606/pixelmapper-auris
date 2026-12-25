"""Drum figures of the tension devices (tension.py).

  snare_build     snare (or clap) 8ths, then 16ths (32nds at the very end in slow songs) with a
                  crescendo: the pop / EDM-pop pre-chorus build. A pattern of its own for the span
                  (like the club build-up roll)           -> pattern_switch + gradual `roll`, `velocity`
  build_fill      a fill over 2 or 4 bars on a live kit: snare + floor tom 8ths, then snare 16ths,
                  in the last half bar doubled down the toms; kick on the beats, the time-keepers stop
                                                          -> deviation `fill` per bar + gradual `roll`, `velocity`
  lift_drums      the pre-chorus drum texture of a band: floor-tom 8ths instead of the hi-hat,
                  snare on all four beats, or open hi-hat 8ths  -> pattern_switch (+ layers enter / leave)
  halftime        kick on 1, snare on 3, quarter-note cymbal    -> pattern_switch
  hat_roll        trap: the hi-hat accelerates into the bar line (8ths -> 16ths -> 32nds)
                                                          -> deviation `roll` + gradual `roll`
  cymbal_swell    soft strokes on the crash getting louder (mallet swell)  -> gradual `velocity`
  crash           a crash on the release downbeat

Spans are bars `[b0, b1)`. All functions return the ids of the layers they wrote ([] = nothing).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.drums import _ev, _part
from gen.compose.part import ACCENT, NORMAL, Ev, sub_scale
from gen.compose.tension_tools import EPS, drums_at, strip

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

KEEPERS = ("hat_closed", "hat_open", "ride", "shaker", "tambourine")


def _steps(ctx: "Ctx", n_bars: int) -> list[tuple[float, float]]:
    """(position from the span start, subdivision) of every stroke of a build over n bars:
    8ths in the first half, 16ths in the second, 32nds in the last half bar below 112 BPM."""
    p = ctx.params
    sub = sub_scale(p.ts)
    span = n_bars * p.bar_beats
    out, pos = [], 0.0
    while pos < span - EPS:
        q = 0.5 * sub if pos < span / 2 - EPS else 0.25 * sub
        if p.bpm < 112 and p.ts == (4, 4) and pos >= span - p.bar_beats / 2 - EPS:
            q = 0.125
        out.append((pos, q))
        pos += q
    return out


def snare_build(ctx: "Ctx", did: int, b0: int, b1: int, t_end: float | None = None) -> list[str]:
    """Snare / clap build over bars [b0, b1)."""
    p = ctx.params
    g = ctx.grid
    role = "snare" if "drums.snare" in ctx.parts else "clap"
    part = _part(ctx, role)
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    if not (ctx.can_ramp(part.id, "roll", t0, t1) and ctx.can_ramp(part.id, "velocity", t0, t1)):
        return []
    n = b1 - b0
    steps = _steps(ctx, n)
    span = n * p.bar_beats
    for i in range(n):
        bar = b0 + i
        evs = [_ev(role, pos - i * p.bar_beats, NORMAL, tags=("roll",), vel=float(0.4 + 0.55 * pos / span))
               for pos, _ in steps if i * p.bar_beats - EPS <= pos < (i + 1) * p.bar_beats - EPS]
        part.put(bar, evs, f"tbuild:{n}@{i}", period=n)
        part.dev[bar] = []
        ctx.on[part.id][bar] = True
    ctx.gradual(part.id, "density", "roll", t0, t1, p.bar_beats / steps[0][1], p.bar_beats / steps[-1][1], device=did)
    ctx.gradual(part.id, "dynamics", "velocity", t0, t1, 0.4, 0.95, device=did)
    return [part.id]


def build_fill(ctx: "Ctx", did: int, b0: int, b1: int, t_end: float | None = None) -> list[str]:
    """A fill over bars [b0, b1) on a live kit (see module docstring)."""
    p = ctx.params
    g = ctx.grid
    snare = _part(ctx, "snare")
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    if not drums_at(ctx, b0, b1) or not (ctx.can_ramp(snare.id, "roll", t0, t1) and ctx.can_ramp(snare.id, "velocity", t0, t1)):
        return []
    n = b1 - b0
    steps = _steps(ctx, n)
    span = n * p.bar_beats
    toms = ("tom_high", "tom_mid", "tom_low")
    done = []
    for i in range(n):
        bar = b0 + i
        adds: dict[str, list[Ev]] = {"kick": [_ev("kick", float(k), NORMAL) for k in range(p.bpb)]}
        for pos, q in steps:
            if not (i * p.bar_beats - EPS <= pos < (i + 1) * p.bar_beats - EPS):
                continue
            vel = float(0.5 + 0.48 * pos / span)
            rel = pos - i * p.bar_beats
            if pos < span / 2 - EPS:  # first half: snare and floor tom together
                roles = ("snare", "tom_low")
            elif i == n - 1 and rel >= p.bar_beats / 2 - EPS:  # last half bar: snare and a tom together, down the toms
                roles = ("snare", toms[min(2, int((rel - p.bar_beats / 2) / (p.bar_beats / 2) * 3 + EPS))])
            else:
                roles = ("snare",)
            for role in roles:
                adds.setdefault(role, []).append(_ev(role, rel, ACCENT if abs(rel % 1.0) < EPS else NORMAL, vel=vel))
        for lid in drums_at(ctx, bar, bar + 1):
            part = ctx.parts[lid]
            part.deviate(bar, "fill", keep=lambda e: False, add=adds.pop(part.role, []))
            done.append(lid)
        for role, evs in adds.items():  # drums that do not play in this bar: a pure deviation
            part = _part(ctx, role)
            if bar not in part.bars:
                part.bars[bar] = []
            part.deviate(bar, "fill", add=evs)
            done.append(part.id)
    ctx.gradual(snare.id, "density", "roll", t0, t1, p.bar_beats / steps[0][1], p.bar_beats / steps[-1][1], device=did)
    ctx.gradual(snare.id, "dynamics", "velocity", t0, t1, 0.5, 0.98, device=did)
    return sorted(set(done))


def lift_drums(ctx: "Ctx", kind: str, b0: int, b1: int) -> list[str]:
    """Pre-chorus drum texture over bars [b0, b1): `toms`, `snare4` or `openhat`."""
    p = ctx.params
    if not drums_at(ctx, b0, b1):
        return []
    eighth = 0.5 * sub_scale(p.ts)
    n8 = int(round(p.bar_beats / eighth))
    done = []
    bars = [b for b in range(b0, b1) if drums_at(ctx, b, b + 1)]  # only where the kit plays (not in a stop)
    if kind == "snare4":
        part = _part(ctx, "snare")
        for bar in bars:
            part.put(bar, [_ev("snare", float(k), ACCENT) for k in range(p.bpb)], "tlift:snare4@0")
            part.dev[bar] = []
            ctx.on[part.id][bar] = True
        return [part.id]
    role = "tom_low" if kind == "toms" else "hat_open"
    done += strip(ctx, [f"drums.{r}" for r in KEEPERS if f"drums.{r}" in ctx.parts and r != role], b0, b1)
    part = _part(ctx, role)
    for bar in bars:
        evs = [_ev(role, k * eighth, ACCENT if abs((k * eighth) % 1.0) < EPS else NORMAL) for k in range(n8)]
        part.put(bar, evs, f"tlift:{kind}@0")
        part.dev[bar] = []
        ctx.on[part.id][bar] = True
    return done + [part.id]


def halftime(ctx: "Ctx", b0: int, b1: int) -> list[str]:
    """Half-time feel over bars [b0, b1) (4/4): kick on 1, snare on 3, the cymbal in quarters."""
    p = ctx.params
    lids = drums_at(ctx, b0, b1)
    if p.ts != (4, 4) or "drums.kick" not in lids or "drums.snare" not in lids:
        return []
    keeper = next((f"drums.{r}" for r in ("ride", "hat_closed", "hat_open") if f"drums.{r}" in lids), None)
    for lid in lids:
        part = ctx.parts[lid]
        for bar in range(b0, b1):
            if bar not in part.bars:
                continue
            if part.role == "kick":
                evs = [_ev("kick", 0.0, ACCENT), _ev("kick", 2.5, NORMAL)] if (bar - b0) % 2 else [_ev("kick", 0.0, ACCENT)]
            elif part.role == "snare":
                evs = [_ev("snare", 2.0, ACCENT)]
            elif lid == keeper:
                evs = [_ev(part.role, float(k), ACCENT if k % 2 == 0 else NORMAL) for k in range(4)]
            else:
                evs = []
            part.put(bar, evs, f"half:{part.role}@{(bar - b0) % 2}", period=2)
            part.dev[bar] = []
    return lids


def hat_roll(ctx: "Ctx", did: int, bar: int, beats: int) -> list[str]:
    """Trap: the closed hat accelerates over the last `beats` beats of `bar` into the bar line."""
    p = ctx.params
    g = ctx.grid
    part = ctx.parts.get("drums.hat_closed")
    if part is None or not part.bars.get(bar):
        return []
    start = p.bar_beats - beats
    t0, t1 = g.t(bar, start), g.bar_start(bar + 1)
    if not ctx.can_ramp(part.id, "roll", t0, t1):
        return []
    adds, pos = [], float(start)
    while pos < p.bar_beats - EPS:
        u = (pos - start) / beats
        q = 0.5 if u < 0.5 - EPS and beats >= 4 else 0.25 if u < (0.75 if beats >= 4 else 0.5) - EPS else 0.125
        adds.append(_ev("hat_closed", pos, NORMAL, vel=float(0.45 + 0.5 * u)))
        pos += q
    part.deviate(bar, "roll", keep=lambda e: e.pos < start - EPS, add=adds)
    ctx.gradual(part.id, "density", "roll", t0, t1, 8.0 if beats >= 4 else 16.0, 32.0, device=did)
    return [part.id]


def cymbal_swell(ctx: "Ctx", did: int, b0: int, b1: int, t_end: float | None = None) -> list[str]:
    """Soft 16th strokes on the crash over bars [b0, b1), from very quiet to medium loud."""
    p = ctx.params
    g = ctx.grid
    part = ctx.parts.get("drums.crash")
    t0, t1 = g.bar_start(b0), (t_end if t_end is not None else g.bar_start(b1))
    if part is None or any(b in part.bars for b in range(b0, b1)) or not ctx.can_ramp(part.id, "velocity", t0, t1):
        return []
    q = 0.25 * sub_scale(p.ts)
    n = int(round(p.bar_beats / q))
    span = (b1 - b0) * n
    for i, bar in enumerate(range(b0, b1)):
        evs = [Ev(pos=k * q, dur=1.0, pitch=49, acc=NORMAL, tags=("swell",), vel=float(0.1 + 0.5 * (i * n + k) / span))
               for k in range(n)]
        part.put(bar, evs, f"swell:{b1 - b0}@{i}")
    ctx.gradual(part.id, "dynamics", "velocity", t0, t1, 0.1, 0.6, device=did)
    return [part.id]


def crash(ctx: "Ctx", bar: int) -> None:
    """A crash on the downbeat of `bar` when the kit plays there and none is written yet."""
    part = ctx.parts.get("drums.crash")
    if part is not None and bar < ctx.n_bars and bar not in part.bars and ctx.any_drums(bar):
        part.put(bar, [_ev("crash", 0.0, ACCENT)], "crash@0")
