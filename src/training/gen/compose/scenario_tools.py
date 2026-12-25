"""Building blocks of the scenario controls (scenario.py): edits of a composition that keep the
label bookkeeping exact, and the snapshot that lets a paired variant undo one edit.

  snapshot / restore   state of a composition run (parts, arrangement, events, ramps, chords,
                       section flags, tension registry) before an edit, and back
  undeviate            give a deviating bar its base pattern content again
  drop_ramps / truncate_ramps / hold_ramp    remove, cut or extend registered gradual changes
  hole                 silence between two positions of a bar (deviation `omit`)
  rename_bars          a new pattern name for a run of bars (a labelled pattern switch)
  reflow / clone_section                     section list edits before the time grid
  warp                 bend the beat times of a grid (tempo ramp, rubato)

All bar spans are `[b0, b1)`. Nothing here draws random numbers.
"""

from __future__ import annotations

import copy
import zlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.part import Ev, Part
from gen.compose.timeline import TimeGrid

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.tension import Registry

EPS = 1e-9
CORE = ("drums.kick", "drums.snare", "drums.clap", "bass.main", "vocal.lead")  # layers that carry a track


def crc(text: str) -> int:
    """Stable 32-bit key of a string (layer id, scenario name) for seeding sub-generators."""
    return zlib.crc32(text.encode())


# ── Snapshot of a composition run ────────────────────────────────────────────


def _copy_part(p: Part) -> Part:
    """Copy of a part that shares its (never mutated in place) events but none of its lists."""
    q = copy.copy(p)
    q.bars = {b: list(evs) for b, evs in p.bars.items()}
    q.on, q.rhythm, q.pitch, q.period = list(p.on), list(p.rhythm), list(p.pitch), list(p.period)
    q.dev = [list(d) for d in p.dev]
    q.automation = {k: list(v) for k, v in p.automation.items()}
    q.info = copy.deepcopy(p.info)
    return q


def snapshot(ctx: "Ctx", reg: "Registry | None" = None) -> dict[str, Any]:
    """Everything an edit after the generators can change (random generators are NOT part of
    it: a paired variant runs the edit, restores this state and keeps the generators advanced,
    so every later random draw is the same in both variants)."""
    return {"parts": {lid: _copy_part(p) for lid, p in ctx.parts.items()},
            "on": {k: v.copy() for k, v in ctx.on.items()},
            "events": copy.deepcopy(ctx.events), "ramps": {k: list(v) for k, v in ctx._ramps.items()},
            "meta": copy.deepcopy(ctx.meta_info), "principles": copy.deepcopy(ctx.principles),
            "spans": [copy.copy(s) for s in ctx.chords.spans], "styles": dict(ctx.styles),
            "sections": [(s.state, s.drop, set(s.flags), s.energy) for s in ctx.sections],
            "reg": None if reg is None else (set(reg.halftime), reg.count)}


def restore(ctx: "Ctx", snap: dict[str, Any], reg: "Registry | None" = None) -> None:
    """Back to a snapshot (see `snapshot`)."""
    ctx.parts.clear()
    ctx.parts.update(snap["parts"])
    ctx.on.clear()
    ctx.on.update(snap["on"])
    ctx.events[:] = snap["events"]
    ctx._ramps.clear()
    ctx._ramps.update(snap["ramps"])
    ctx.meta_info.clear()
    ctx.meta_info.update(snap["meta"])
    ctx.principles[:] = snap["principles"]
    ctx.chords.spans[:] = snap["spans"]
    ctx.styles.clear()
    ctx.styles.update(snap["styles"])
    for s, (state, drop, flags, energy) in zip(ctx.sections, snap["sections"]):
        s.state, s.drop, s.flags, s.energy = state, drop, set(flags), energy
    if reg is not None and snap["reg"] is not None:
        reg.halftime, reg.count = set(snap["reg"][0]), snap["reg"][1]
        # The registry lists the very event dicts of ctx.events (later clean-up edits them).
        reg.devices = sorted((e for e in ctx.events if e["type"] == "tension_device"), key=lambda e: e["id"])


# ── Bars and deviations ──────────────────────────────────────────────────────


def sounding(ctx: "Ctx", b0: int, b1: int, fx: bool = False, crash: bool = False) -> list[str]:
    """Layers with notes somewhere in bars [b0, b1) (effects and the crash only on request)."""
    return [lid for lid, p in ctx.parts.items() if (fx or not lid.startswith("fx.")) and (crash or p.role != "crash")
            and any(p.bars.get(b) for b in range(max(b0, 0), min(b1, ctx.n_bars)))]


def plays_all(ctx: "Ctx", lid: str, b0: int, b1: int) -> bool:
    """True when the layer has notes in every bar of [b0, b1)."""
    p = ctx.parts.get(lid)
    return p is not None and b0 >= 0 and b1 <= ctx.n_bars and all(p.bars.get(b) for b in range(b0, b1))


def clean(ctx: "Ctx", lid: str, b0: int, b1: int) -> bool:
    """True when no bar of [b0, b1) of the layer carries a deviation."""
    p = ctx.parts[lid]
    return not any(p.dev[b] for b in range(max(b0, 0), min(b1, ctx.n_bars)))


def undeviate(part: Part, bar: int) -> bool:
    """Give a deviating bar its base pattern content again: equal base keys without a deviation
    mean equal content (part.py), so the nearest such bar is copied. Notes of a layer that is
    not arranged in the bar (toms that only play a fill) are removed. False = no source bar."""
    if not part.dev[bar]:
        return True
    if not part.on[bar]:
        part.bars.pop(bar, None)
        part.dev[bar] = []
        return True
    twins = [b for b in part.bars if b != bar and part.on[b] and not part.dev[b]
             and part.rhythm[b] == part.rhythm[bar] and part.pitch[b] == part.pitch[bar]]
    if not twins:
        return False
    src = min(twins, key=lambda b: abs(b - bar))
    part.bars[bar] = list(part.bars[src])
    part.dev[bar] = []
    return True


def clear_fills(ctx: "Ctx", b0: int, b1: int) -> bool:
    """Remove the drum deviations (fills, rolls, drop-outs) of bars [b0, b1). False when a bar
    could not be restored (it keeps its deviation)."""
    ok = True
    for lid, part in list(ctx.parts.items()):
        if lid.startswith("drums.") and part.role != "crash":
            for b in range(max(b0, 0), min(b1, ctx.n_bars)):
                ok = undeviate(part, b) and ok
    return ok


def clear_oneshots(ctx: "Ctx", b0: int, b1: int, lids: tuple[str, ...] | None = None) -> None:
    """Remove effect notes / crashes that start in bars [b0, b1) together with their ramps."""
    t0, t1 = ctx.grid.bar_start(b0), ctx.grid.bar_start(b1)
    hit = set()
    for lid, part in ctx.parts.items():
        if not part.oneshot or (lids is not None and lid not in lids):
            continue
        for b in range(b0, b1):
            if b in part.bars:
                part.clear(b)
                hit.add(lid)
    drop_ramps(ctx, lambda lid, prm, a, b: lid in hit and a >= t0 - 1e-6 and a < t1 - 1e-6)


def hole(ctx: "Ctx", lids: list[str], bar: int, p0: float, p1: float, resume: bool = True) -> list[str]:
    """Silence from position `p0` to `p1` of `bar` in the given layers: onsets are dropped
    (deviation `omit`), notes ringing into the hole are shortened and, when the hole ends
    inside the bar and `resume`, struck again after it (deviation `extra`). Returns the layers
    it changed."""
    bb = ctx.params.bar_beats
    done = []
    for lid in lids:
        part = ctx.parts[lid]
        ringing: list[tuple[Ev, float]] = []
        for b in range(max(0, bar - 40), bar + 1):  # (a riser can be held for many bars)
            evs = part.bars.get(b)
            if not evs:
                continue
            out = []
            for e in evs:
                start = (b - bar) * bb + e.pos
                if start < p0 - EPS and start + e.dur > p0 + 1e-6:
                    ringing.append((e, start + e.dur))
                    e = replace(e, dur=max(0.05, p0 - start))
                out.append(e)
            part.bars[b] = out
        hit = bool(ringing)
        evs = part.bars.get(bar)
        if evs and any(p0 - EPS <= e.pos < p1 - EPS for e in evs):
            part.deviate(bar, "omit", keep=lambda e: not (p0 - EPS <= e.pos < p1 - EPS))
            for kind in ("fill", "roll"):  # a fill whose notes are all gone is no fill any more
                if kind in part.dev[bar] and not any(kind in e.tags for e in part.bars[bar]):
                    part.dev[bar].remove(kind)
            hit = True
        if resume and p1 < bb - EPS and part.on[bar] and bar in part.bars:
            adds = [replace(e, pos=p1, dur=end - p1, tags=()) for e, end in ringing if end - p1 > 0.3]
            if adds:
                part.deviate(bar, "extra", add=adds)
        if hit:
            done.append(lid)
    return done


def scale_velocity(ctx: "Ctx", lid: str, b0: int, b1: int, factor: Callable[[float], float]) -> None:
    """Multiply the velocities of the layer's notes in bars [b0, b1) by `factor(x)`, `x` = bar
    position as a float (bar + pos / beats per bar)."""
    from gen.compose.tension_tools import _base_vel  # (velocity the humaniser would start from)

    part = ctx.parts[lid]
    bb = ctx.params.bar_beats
    for b in range(b0, b1):
        if part.bars.get(b):
            part.bars[b] = [replace(e, vel=float(np.clip(_base_vel(part, e) * factor(b + e.pos / bb), 0.05, 1.0)))
                            for e in part.bars[b]]


# ── Pattern names ────────────────────────────────────────────────────────────


def rename_key(key: str | None, suffix: str) -> str | None:
    """Base key with `suffix` appended to its pattern name (`name@phase` -> `name<suffix>@phase`)."""
    if key is None:
        return None
    name, sep, rest = key.partition("@")
    return f"{name}{suffix}{sep}{rest}"


def rephase_key(key: str | None, suffix: str) -> str | None:
    """Base key with `suffix` appended to its phase: the same pattern, another bar of it."""
    return None if key is None else f"{key}{suffix}" if "@" in key else f"{key}@{suffix}"


def base_name(key: str | None) -> str | None:
    """Pattern name of a base key."""
    return None if key is None else key.split("@", 1)[0]


# ── Gradual changes ──────────────────────────────────────────────────────────


def drop_ramps(ctx: "Ctx", pred: Callable[[str, str, float, float], bool]) -> int:
    """Remove the registered gradual changes for which `pred(layer, param, t0, t1)` holds, with
    their label events. Returns how many were removed."""
    gone = set()
    for (lid, prm), ramps in ctx._ramps.items():
        keep = []
        for r in ramps:
            if pred(lid, prm, r[0], r[1]):
                gone.add((lid, prm, round(r[0], 6), round(r[1], 6)))
            else:
                keep.append(r)
        ctx._ramps[(lid, prm)] = keep
    if gone:
        def key(e: dict) -> tuple:
            a, b = (e["t"], e["t_end"]) if e["type"] == "gradual_start" else (e["t_start"], e["t"])
            return (e.get("layer"), e.get("param"), round(a, 6), round(b, 6))

        ctx.events[:] = [e for e in ctx.events if not (e["type"] in ("gradual_start", "gradual_end") and key(e) in gone)]
    return len(gone)


def truncate_ramps(ctx: "Ctx", t_cut: float, lids: list[str] | None = None) -> int:
    """Gradual changes that run across `t_cut` end there (their end value is what the ramp had
    reached): the sound they describe stops at `t_cut`. Returns how many were cut."""
    n = 0
    for (lid, prm), ramps in ctx._ramps.items():
        if lids is not None and lid not in lids:
            continue
        for i, (t0, t1, v0, v1, reset) in enumerate(ramps):
            if not (t0 < t_cut - 1e-6 and t1 > t_cut + 1e-6):
                continue
            v = v0 + (v1 - v0) * (t_cut - t0) / (t1 - t0)
            ramps[i] = (t0, t_cut, v0, v, reset)
            for e in ctx.events:
                if e.get("layer") != lid or e.get("param") != prm:
                    continue
                if e["type"] == "gradual_start" and abs(e["t"] - t0) < 1e-6 and abs(e["t_end"] - t1) < 1e-6:
                    e["t_end"], e["to"] = t_cut, v
                elif e["type"] == "gradual_end" and abs(e["t_start"] - t0) < 1e-6 and abs(e["t"] - t1) < 1e-6:
                    e["t"], e["to"] = t_cut, v
            n += 1
    return n


def level_at(ctx: "Ctx", lid: str, param: str, t: float, default: float) -> float:
    """Value an automation parameter has at time `t` outside any ramp: what the last ramp before
    it left behind (ramps without a reset hold their end value), else the default."""
    before = [r for r in ctx._ramps.get((lid, param), []) if r[1] <= t + 1e-6]
    if not before:
        return default
    last = max(before, key=lambda r: r[1])
    return default if last[4] is not None else float(last[3])


def hold_ramp(ctx: "Ctx", lid: str, param: str, t0: float, t1: float, value: float) -> None:
    """Keep an automation parameter at `value` from t0 to t1 and let it fall back to its default
    there (the plateau after a ramp). No label event: nothing changes gradually."""
    if t1 > t0 + 1e-6:
        ctx._ramps.setdefault((lid, param), []).append((t0, t1, value, value, t1))


# ── Sections (before the time grid) ──────────────────────────────────────────


def reflow(sections: list[SectionPlan]) -> None:
    """Recompute the start bars after a section was added, removed or resized."""
    bar = 0
    for s in sections:
        s.start_bar = bar
        bar += s.n_bars


def clone_section(src: SectionPlan, **changes: Any) -> SectionPlan:
    """Copy of a section plan with some fields replaced (flags are copied)."""
    new = copy.copy(src)
    new.flags = set(src.flags)
    for k, v in changes.items():
        setattr(new, k, set(v) if k == "flags" else v)
    return new


def phrase_of(n_bars: int, club: bool) -> int:
    """Phrase length of a section of `n_bars` (the rule of form.finish)."""
    if club:
        return 8 if n_bars % 8 == 0 else 4 if n_bars % 4 == 0 else n_bars
    return 4 if n_bars >= 4 else n_bars


# ── Time grid ────────────────────────────────────────────────────────────────


def warp(grid: TimeGrid, factor: np.ndarray) -> TimeGrid:
    """Grid whose beat `i` lasts `factor[i]` times as long (first downbeat unchanged)."""
    bt = grid.beat_times
    durs = np.diff(bt) * np.asarray(factor, dtype=np.float64)
    return TimeGrid(grid.bpb, grid.beat_unit, grid.n_bars, np.concatenate([[bt[0]], bt[0] + np.cumsum(durs)]))
