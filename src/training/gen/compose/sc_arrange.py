"""Scenario families `swap`, `acoustic` and `static`: who plays when.

  swap_same_bar      layers leave and other layers join at the same bar (instrumentation swap)
  staggered_entries  layers that would enter together enter one bar apart
  acoustic_lineup    a whole track without drums and bass: guitar + voice, piano + voice, pads + piano
  static_stretch     32 bars and more in which nothing changes (a true negative)
  busy_stretch       16 bars in which something joins or leaves in every bar

The arrangement edits happen before the generators write notes, so every layer plays its normal
patterns and the labels (layer_enter / layer_leave, active bars) follow by themselves.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from gen.compose.rand import chance, pick, pick_weighted
from gen.compose.tension_tools import _base_vel
from gen.compose.variation import vel_factor
from gen.compose.sc_build import device_free
from gen.compose.sc_decoy import GROOVES
from gen.compose.scenario import ALL, Scn, St, register
from gen.compose.scenario_tools import CORE, clear_oneshots, drop_ramps, hole, reflow, sounding, undeviate

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry


def side_layers(ctx: "Ctx") -> list[str]:
    """Layers that can come and go without the track falling apart: no core layer, no one-shot,
    no effect, and no drum of a live kit (a kit enters and leaves as a whole)."""
    live = ctx.params.live_drums or ctx.params.genre == "band"
    return [l for l in ctx.on if l in ctx.parts and l not in CORE and not ctx.parts[l].oneshot and not l.startswith("fx.")
            and not (live and l.startswith("drums."))]


def changes_at(ctx: "Ctx", bar: int) -> tuple[list[str], list[str]]:
    """(layers entering, layers leaving) the arrangement at `bar`, as the labels will see it."""
    parts = [(l, p) for l, p in ctx.parts.items() if not p.oneshot]
    return ([l for l, p in parts if p.on[bar] and not p.on[bar - 1]], [l for l, p in parts if not p.on[bar] and p.on[bar - 1]])


# ── swap_same_bar ────────────────────────────────────────────────────────────


def _swap_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """In the middle of a section one or two layers stop and as many others start."""
    cands = []
    for sec in ctx.sections:
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        mid = a + max(sec.phrase_len, (sec.n_bars // 2) // max(1, sec.phrase_len) * sec.phrase_len)
        side = [l for l in side_layers(ctx) if ctx.on[l][a:b].all()]
        if sec.kind in GROOVES and sec.n_bars >= 8 and "sc" not in sec.flags and a + 2 <= mid <= b - 2 and len(side) >= 2 \
                and run.free(mid - 2, mid + 2):
            cands.append((sec, mid, side))
    if not cands:
        return run.skip(st, "no_section_with_two_side_layers")
    sec, mid, side = cands[int(st.rng.integers(len(cands)))]
    k = min(len(side) // 2, int(pick(st.rng, [1, 2])))
    order = [side[i] for i in st.rng.permutation(len(side))]
    out, inn = order[:k], order[k:2 * k]
    for lid in out:
        ctx.on[lid][mid:sec.start_bar + sec.n_bars] = False
    for lid in inn:
        ctx.on[lid][sec.start_bar:mid] = False
    run.claim(mid - 2, mid + 2)
    st.data.update(sec=sec, mid=mid, out=out, inn=inn)


def _swap_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Record the swap as the labels see it."""
    mid, sec = st.data["mid"], st.data["sec"]
    enter, leave = changes_at(ctx, mid)
    if not (set(st.data["inn"]) <= set(enter) and set(st.data["out"]) <= set(leave)):
        return run.skip(st, "layers_did_not_follow")
    run.claims.remove((mid - 2, mid + 2))
    run.note(st, ctx, mid, mid + 1, touch=(sec.start_bar, sec.start_bar + sec.n_bars), enter=enter, leave=leave,
             layers_before=len(sounding(ctx, mid - 1, mid)), layers_after=len(sounding(ctx, mid, mid + 1)))


# ── staggered_entries ────────────────────────────────────────────────────────


def _stagger_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """At a section start where three or more layers enter together, they enter a bar apart."""
    live = ctx.params.live_drums or ctx.params.genre == "band"
    cands = []
    for sec in ctx.sections[1:]:
        b = sec.start_bar
        if sec.n_bars < 8 or "sc" in sec.flags or not run.free(b, b + 4):
            continue
        lids = [l for l, arr in ctx.on.items() if l in ctx.parts and not ctx.parts[l].oneshot and not l.startswith("fx.")
                and arr[b:b + 4].all() and not arr[b - 1]]
        # A live kit is one unit: its drums enter together.
        units = [[l for l in lids if l.startswith("drums.")]] if live else [[l] for l in lids if l.startswith("drums.")]
        units = [u for u in units if u] + [[l] for l in lids if not l.startswith("drums.")]
        if len(units) >= 3:
            cands.append((b, units))
    if not cands:
        return run.skip(st, "no_joint_entry")
    b, units = cands[int(st.rng.integers(len(cands)))]
    order = [units[i] for i in st.rng.permutation(len(units))]
    offsets = {}
    for j, unit in enumerate(order[:4]):
        for lid in unit:
            ctx.on[lid][b:b + j] = False
            offsets[lid] = j
    run.claim(b, b + 4)
    st.data.update(b=b, offsets=offsets)


def _stagger_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Record the entries as the labels see them."""
    b, offsets = st.data["b"], st.data["offsets"]
    real = {l: next((j for j in range(0, 5) if ctx.parts[l].on[b + j]), None) for l in offsets}
    bars = sorted({j for j in real.values() if j is not None})
    if len(bars) < 3:
        return run.skip(st, "layers_did_not_follow")
    run.claims.remove((b, b + 4))
    run.note(st, ctx, b, b + bars[-1] + 1, offsets={l: j for l, j in real.items() if j is not None}, entry_bars=len(bars))


# ── acoustic_lineup ──────────────────────────────────────────────────────────

LINEUPS = {
    "pop": {"guitar_voice": ("guitar.strum", ["vocal.lead"], ["vocal.double"]),
            "piano_voice": ("keys.piano", ["vocal.lead"], ["keys.pad", "vocal.double"]),
            "pad_ensemble": ("keys.piano", ["keys.pad"], ["vocal.lead", "synth.arp"])},
    "band": {"guitar_voice": ("guitar.rhythm", ["vocal.lead"], ["vocal.double"]),
             "piano_voice": ("keys.piano", ["vocal.lead"], ["vocal.double"])},
}


def _acoustic_roster(run: "Run", st: St, genre: str, roster: list) -> list:
    """Keep only the layers of the line-up (param `lineup`); missing ones are created."""
    from gen.compose.roster import ROSTERS, LayerSpec, P

    table = LINEUPS[genre]
    name = st.params.get("lineup") or pick_weighted(st.rng, {k: 1.0 for k in table})
    main, must, may = table[name]
    have = {spec.id: (spec, style) for spec, style in roster}
    out = []
    for lid in [main] + must + [l for l in may if l in have and chance(st.rng, 0.5)]:
        if lid in have:
            out.append(have[lid])
        elif genre == "band":  # (band.py builds its own specs: any layer of its line-up plays everywhere)
            role, style = {"keys.piano": ("piano", "piano_comp"), "vocal.lead": ("vocal", "vocal")}.get(lid, ("guitar_strum", "strum"))
            out.append((LayerSpec(lid, role, 1.0, P()), style))
        else:
            spec = next(s for s in ROSTERS[genre] if s.id == lid)
            out.append((spec, pick_weighted(st.rng, spec.style)))
    st.data.update(lineup=name, main=main)
    return out


def _acoustic_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """The accompanying instrument plays from the first to the last bar."""
    ctx.on[st.data["main"]][:] = True


def _acoustic_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Nothing but the line-up sounds (no crash, no effect); record it."""
    for lid, part in ctx.parts.items():
        if lid.startswith(("drums.", "bass.", "fx.")):
            for bar in list(part.bars):
                part.clear(bar)
    main = ctx.parts[st.data["main"]]
    names = {str(k).split("@")[0] for k in main.rhythm if k}
    run.note(st, ctx, 0, ctx.n_bars, lineup=st.data["lineup"], layers=sounding(ctx, 0, ctx.n_bars), patterns=len(names))
    run.claims.pop()  # (the line-up is the whole track: other scenarios may still use its bars)


# ── static_stretch ───────────────────────────────────────────────────────────

STATIC_BARS = 32


def _static_plan(run: "Run", st: St, params, sections: list) -> None:
    """Make one groove-like section at least 40 bars long (8 bars to settle + 32 static)."""
    cands = [i for i in range(1, len(sections) - 1) if sections[i].kind in ("groove", "drop", "verse")
             and sections[i].state != "buildup" and "sc" not in sections[i].flags]
    if not cands:
        return run.skip(st, "no_groove_section")
    i = max(cands, key=lambda k: (sections[k].n_bars, -k))
    sec = sections[i]
    old = sec.n_bars
    sec.n_bars = max(old, STATIC_BARS + 8)
    if sum(s.n_bars for s in sections) * params.bar_beats * 60.0 / params.bpm > 296.0:
        sec.n_bars = old
        return run.skip(st, "track_too_long")
    sec.flags.update({"sc", "static"})
    reflow(sections)
    st.data["sec"] = sec
    run.own(sections[i + 1])


def _static_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Freeze the section: one block of 4 / 8 / 16 bars without any deviation is repeated to the
    end of the section; ramps, one-shots, sung vocals and line-up changes inside are removed."""
    sec = st.data["sec"]
    a, b = sec.start_bar, sec.start_bar + sec.n_bars
    key = ctx.chords.bar_key
    win = None
    for P in (4, 8, 16):  # smallest period over which the chords repeat for 32 bars
        run_start = None
        for r in range(a + 4 + P, b + 1):
            same = r < b and key(r) == key(r - P)
            if same and run_start is None:
                run_start = r
            if not same and run_start is not None:
                if r - (run_start - P) >= STATIC_BARS and (win is None or r - (run_start - P) > win[1] - win[0]):
                    win = (run_start - P, r, P)
                run_start = None
        if win is not None:
            break
    if win is None:
        return run.skip(st, "chords_not_periodic")
    w0, w1, P = win
    if any(d.get("source") != "mutes" and d["bar"] < w1 and d["bar_end"] > w0 for d in reg.devices) or not run.free(w0, w1):
        return run.skip(st, "device_in_window")
    sung = [l for l in ctx.parts if l.startswith("vocal.") and ctx.styles.get(l) in ("vocal", "double")]
    frozen = [(l, p) for l, p in ctx.parts.items() if not p.oneshot and l not in sung and ctx.styles.get(l) != "rap"]

    def restorable(p, bar) -> bool:
        return not p.dev[bar] or not p.on[bar] or any(
            x != bar and p.on[x] and not p.dev[x] and p.rhythm[x] == p.rhythm[bar] and p.pitch[x] == p.pitch[bar] for x in p.bars)

    block = next((s for s in range(w0, w1 - P + 1, P)
                  if all(len({p.on[x] for x in range(s, s + P)}) == 1 and all(restorable(p, x) for x in range(s, s + P))
                         for _, p in frozen)), None)
    if block is None:
        return run.skip(st, "no_clean_block")
    # From here on the track is edited.
    reg.remove(lambda d: d.get("source") == "mutes" and d["bar"] < w1 and d["bar_end"] > w0)
    for name in ("mutes", "band_dynamics"):
        if name in ctx.meta_info:
            span = (lambda m: (m["bar"], m["bar"] + 1)) if name == "mutes" else (lambda m: tuple(m["bars"]))
            ctx.meta_info[name] = [m for m in ctx.meta_info[name] if not (span(m)[0] < w1 and span(m)[1] > w0)]
    for _, p in frozen:
        for x in range(block, block + P):
            undeviate(p, x)
    for lid, p in frozen:
        for x in list(range(w0, block)) + list(range(block + P, w1)):
            src = block + (x - block) % P
            if src in p.bars:
                p.bars[x] = list(p.bars[src])
            else:
                p.bars.pop(x, None)
            p.on[x], p.rhythm[x], p.pitch[x], p.period[x], p.dev[x] = p.on[src], p.rhythm[src], p.pitch[src], p.period[src], []
            ctx.on[lid][x] = ctx.on[lid][src]
    for lid in sung:
        for x in range(w0, w1):
            ctx.parts[lid].clear(x)
            ctx.on[lid][x] = False
    # Slow level movement of hats / percussion / sequences (`info["vel_lfo"]`, up to +-30 %) is
    # cancelled inside the stretch: the velocities are written out as the inverse of the LFO.
    bb = ctx.params.bar_beats
    for lid, p in frozen:
        if p.info.get("vel_lfo"):
            for x in range(w0, w1):
                if p.bars.get(x):
                    p.bars[x] = [replace(e, vel=float(_base_vel(p, e) / vel_factor(p.info, x, e.pos, bb))) for e in p.bars[x]]
    clear_oneshots(ctx, w0, w1)
    t0, t1 = ctx.grid.bar_start(w0), ctx.grid.bar_start(w1)
    drop_ramps(ctx, lambda lid, prm, x0, x1: x0 < t1 - 1e-6 and x1 > t0 + 1e-6)
    run.note(st, ctx, w0, w1, period=P, block=block, layers=sounding(ctx, w0, w1), polarity="neutral")


# ── busy_stretch ─────────────────────────────────────────────────────────────

BUSY_BARS = 16


def _busy_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """In every bar of a 16-bar window one side layer starts or stops."""
    side = side_layers(ctx)
    cands = [sec for sec in ctx.sections if sec.kind in GROOVES and sec.n_bars >= 12 and "sc" not in sec.flags
             and run.free(sec.start_bar, sec.start_bar + sec.n_bars)]
    if len(side) < 2 or not cands:
        return run.skip(st, "no_window_or_side_layers")
    long = [sec for sec in cands if sec.n_bars >= BUSY_BARS + 4]
    sec = (long or cands)[int(st.rng.integers(len(long or cands)))]
    n = BUSY_BARS if long else 8  # (songs with short sections: an 8-bar window)
    s = sec.start_bar + ((sec.n_bars - n) // 2) // 4 * 4
    order = [side[i] for i in st.rng.permutation(len(side))]
    cur = {l: bool(ctx.on[l][s - 1]) if s > 0 else False for l in order}
    for i in range(n):
        lid = order[i % len(order)]
        cur[lid] = not cur[lid]
        ctx.on[lid][s + i:s + n] = cur[lid]
    run.claim(s, s + n)
    st.data.update(s=s, n=n)


def _busy_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Add a left-out last beat in every second bar and count what really changes per bar."""
    s, n = st.data["s"], st.data["n"]
    bb = ctx.params.bar_beats
    for bar in range(s + 1, s + n, 2):
        lids = [l for l in sounding(ctx, bar, bar + 1) if not ctx.parts[l].dev[bar] and ctx.parts[l].on[bar]
                and any(e.pos >= bb - 1 for e in ctx.parts[l].bars[bar])]
        if lids:
            hole(ctx, [lids[int(st.rng.integers(len(lids)))]], bar, bb - 1, bb)
    moved = [bool(sum(map(len, changes_at(ctx, bar)))) for bar in range(s, s + n)]
    devs = [any(p.dev[bar] for p in ctx.parts.values()) for bar in range(s, s + n)]
    run.claims.remove((s, s + n))
    run.note(st, ctx, s, s + n, bars_with_join_or_leave=int(np.sum(moved)),
             bars_with_change=int(np.sum(np.array(moved) | np.array(devs))), polarity="neutral")


# ── Catalogue ────────────────────────────────────────────────────────────────

register(Scn(
    "swap_same_bar", "swap", ALL, "neutral",
    practice="instrumentation swaps at constant density: the piano hands over to the guitar, one percussion loop "
             "replaces another, in the same bar",
    how="in the middle of a section (on a phrase start) one or two side layers leave and as many others, which rested "
        "in the first half, enter",
    labels="`layer_leave` and `layer_enter` of different layers at the same bar; event `scenario` with `enter`, `leave`, "
           "layer counts before / after",
    needs="nothing new; enter and leave are separate streams, both must fire although the level stays",
    arrange=_swap_arrange, apply=_swap_apply))

register(Scn(
    "staggered_entries", "swap", ALL, "neutral",
    practice="layers that come in one after another (bar by bar) at the start of a section instead of all on the one",
    how="at a section start where at least three layers (a live kit counts as one) enter together, they enter 0, 1, 2, 3 "
        "bars after the bar line",
    labels="`layer_enter` events in consecutive bars; event `scenario` with `offsets` per layer. Entries inside a bar "
           "(a beat apart) are not written: `layer_enter` is defined on bar lines",
    needs="nothing new; several small `enter` events instead of one big one",
    arrange=_stagger_arrange, apply=_stagger_apply))

register(Scn(
    "acoustic_lineup", "acoustic", ("pop", "band"), "neutral",
    practice="drumless line-ups: singer-songwriter (strummed or picked guitar + voice), piano ballad, pads + piano",
    how="the roster is reduced to the line-up (param `lineup`: guitar_voice, piano_voice, pad_ensemble (pop only)); the "
        "instrument plays in every bar; form, harmony, vocal writing and tension recipes are the normal ones",
    labels="no drum, bass or effect layer in the track; `pattern` = strumming / picking / comping clips of the "
           "instrument (pattern_switch where it changes, e.g. arpeggio -> strum in the chorus); `track.scenarios`",
    needs="nothing new, but salience must work with 2-4 layers (FLOOR in salience.py makes every change small there)",
    roster=_acoustic_roster, arrange=_acoustic_arrange, apply=_acoustic_apply, excludes=("busy_stretch", "swap_same_bar")))

register(Scn(
    "static_stretch", "static", ALL, "neutral",
    practice="long static stretches: a club groove, a vamp or a beat that runs unchanged for 32 bars and more",
    how="a groove / drop / verse section is made at least 40 bars long; from its 5th-8th bar on one block of 4, 8 or 16 "
        "bars (the chord loop) without any fill or one-off is repeated; ramps, crashes, effects, sung vocals and "
        "line-up changes inside are removed, slow hi-hat / percussion level movement is cancelled (rap goes on)",
    labels="no pattern_switch, deviation, layer_enter / leave, gradual or tension event inside the span; section flag "
           "`static`; event `scenario` with `period`",
    needs="nothing new; every event head must stay silent, `age` saturates",
    plan=_static_plan, apply=_static_apply))

register(Scn(
    "busy_stretch", "static", ALL, "neutral",
    practice="very busy arrangements in which something changes in every bar (dense ear-candy, live remix edits)",
    how="in a 16-bar window one side layer starts or stops in every bar; in every second bar one layer leaves out its "
        "last beat",
    labels="`layer_enter` / `layer_leave` in (nearly) every bar, deviation `omit`; event `scenario` with the counts",
    needs="nothing new; event targets overlap (soft windows of 0.5-2 s) - check the loss handles one event per bar",
    arrange=_busy_arrange, apply=_busy_apply, excludes=("acoustic_lineup",)))
