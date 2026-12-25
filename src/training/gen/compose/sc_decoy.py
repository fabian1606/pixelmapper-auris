"""Scenario family `decoy`: rises that are NOT tension (the negatives of the tension target).

  decoy_mix_move   one layer simply gets louder over 4-8 bars and stays there (a mix move)
  decoy_swell      everybody gets louder for a few bars and comes back (a crescendo that subsides)
  decoy_filter     a long filter opening inside a groove that leads to nothing
  decoy_fill       a drum fill in the middle of a phrase, after which the same groove goes on

The line between tension and not-tension (README "Scenario controls"): tension needs a rise that
is aimed at a point where something happens. A decoy peaks or ends in the MIDDLE of a phrase,
nothing enters, leaves or switches at its end, and what rose either stays (plateau) or comes back
the way it went. Their gradual events carry `tension: false` so the tension target can skip them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.rand import pick
from gen.compose.sc_build import device_free, harmony
from gen.compose.scenario import ALL, CLUB, Scn, St, register
from gen.compose.scenario_tools import clean, hold_ramp, level_at, scale_velocity, sounding

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry

GROOVES = ("verse", "chorus", "groove", "drop")


def windows(run: "Run", ctx: "Ctx", reg: "Registry", n: int, kinds: tuple[str, ...] = GROOVES, lead: int = 0,
            tail: int = 2, phase: int = 0, ok=None) -> list[tuple]:
    """Candidate windows of `n` bars inside one section: (section, first bar). The window starts
    `phase` bars after a phrase start, at least `lead` bars into the section, ends `tail` bars
    before its end, is used by no other scenario and carries no tension device."""
    out = []
    for sec in ctx.sections:
        if sec.kind not in kinds or sec.state == "buildup" or "sc" in sec.flags:
            continue  # (sections another scenario shaped are left alone)
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        for s in range(a + phase, b - n - tail + 1, max(1, sec.phrase_len)):
            if s >= a + lead and run.free(s, s + n) and device_free(reg, s, s + n) and (ok is None or ok(sec, s)):
                out.append((sec, s))
    return out


def sounding_in(ctx: "Ctx", lid: str, b0: int, b1: int) -> int:
    """Number of bars in [b0, b1) in which the layer has notes."""
    return sum(bool(ctx.parts[lid].bars.get(b)) for b in range(b0, b1))


def take(st: St, cands: list):
    """One random candidate (None when there is none)."""
    return cands[int(st.rng.integers(len(cands)))] if cands else None


def _mark(st: St) -> dict:
    """Label fields of a decoy's gradual events."""
    return {"tension": False, "scenario": st.name}


# ── decoy_mix_move ───────────────────────────────────────────────────────────


def _mix_move(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """One harmony layer rises by 4-7 dB over 4 or 8 bars (whole phrases), starting and ending in
    the middle of a phrase, and keeps that level to the end of its section."""
    g = ctx.grid
    want = int(st.params.get("bars", pick(st.rng, [4, 8])))

    def layer(s, n, end):
        # (a layer that has been playing for at least 4 bars: the rise is not its entry)
        lids = [l for l in harmony(ctx, s, s + n) if s >= 4 and all(ctx.parts[l].on[s - 4:end]) and sounding_in(ctx, l, s - 4, s) >= 3
                and ctx.can_ramp(l, "gain_db", g.bar_start(s), g.bar_start(end))
                and abs(level_at(ctx, l, "gain_db", g.bar_start(s), 0.0)) < 1e-6]
        return lids[0] if lids else None

    cands = []
    for sec, s in windows(run, ctx, reg, 1, tail=1):
        L, end = sec.phrase_len, sec.start_bar + sec.n_bars
        n = want if want % L == 0 else L  # whole phrases: starting mid-phrase, the rise also ends mid-phrase
        s += L // 2
        if L >= 2 and s + n <= end - 1 and run.free(s, end) and device_free(reg, s, s + n) and layer(s, n, end):
            cands.append((sec, s, n))
    got = take(st, cands)
    if got is None:
        return run.skip(st, "no_window")
    sec, s, n = got
    end = sec.start_bar + sec.n_bars
    lid = layer(s, n, end)
    up = float(st.rng.uniform(4.0, 7.0))
    ctx.gradual(lid, "dynamics", "gain_db", g.bar_start(s), g.bar_start(s + n), 0.0, up, fields=_mark(st))
    hold_ramp(ctx, lid, "gain_db", g.bar_start(s + n), g.bar_start(end), up)
    run.note(st, ctx, s, s + n, touch=(s, end), layers=[lid], rise_db=round(up, 2), outcome="plateau")


# ── decoy_swell ──────────────────────────────────────────────────────────────


def _swell(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Velocities of every layer rise to x1.25-1.4 at the middle of a phrase and fall back."""
    g = ctx.grid
    got = take(st, [(sec, s) for sec, s in windows(run, ctx, reg, 2, tail=0, ok=lambda sec, s: sec.phrase_len >= 4 and len(sounding(ctx, s, s + 2)) >= 2)
                    if s + sec.phrase_len <= sec.start_bar + sec.n_bars and run.free(s, s + sec.phrase_len)
                    and device_free(reg, s, s + sec.phrase_len)])
    if got is None:
        return run.skip(st, "no_window")
    sec, s = got
    half = sec.phrase_len // 2
    n = 2 * half
    # Harder playing (velocities) and louder (level): velocity alone moves the rendered level by
    # about 1 dB only, the level automation makes the swell 3-5 dB.
    f = float(st.rng.uniform(1.15, 1.3))
    up = float(st.rng.uniform(3.0, 5.0))
    t0, tm, t1 = g.bar_start(s), g.bar_start(s + half), g.bar_start(s + n)
    done = []
    for lid in sounding(ctx, s, s + n):
        if not (ctx.can_ramp(lid, "velocity", t0, t1) and ctx.can_ramp(lid, "gain_db", t0, t1)) \
                or abs(level_at(ctx, lid, "gain_db", t0, 0.0)) > 1e-6:
            continue
        scale_velocity(ctx, lid, s, s + n, lambda x: 1.0 + (f - 1.0) * (1.0 - abs(x - (s + half)) / half))
        ctx.gradual(lid, "dynamics", "velocity", t0, tm, 0.7, round(min(1.0, 0.7 * f), 3), fields=_mark(st))
        ctx.gradual(lid, "dynamics", "velocity", tm, t1, round(min(1.0, 0.7 * f), 3), 0.7, fields=_mark(st))
        ctx.gradual(lid, "dynamics", "gain_db", t0, tm, 0.0, up, fields=_mark(st))
        ctx.gradual(lid, "dynamics", "gain_db", tm, t1, up, 0.0, fields=_mark(st))
        done.append(lid)
    if not done:
        return run.skip(st, "no_layer")
    run.note(st, ctx, s, s + n, layers=done, rise_db=round(up, 2), rise_factor=round(f, 3), peak_bar=s + half, outcome="subsides")


# ── decoy_filter ─────────────────────────────────────────────────────────────


def _filter(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """The harmony layers are filtered down over 2 bars and open again over 4-16 bars; the
    opening ends 2 bars into a phrase and nothing happens there."""
    g = ctx.grid
    n = int(st.params.get("bars", pick(st.rng, [8, 16] if ctx.params.genre in CLUB else [4, 8])))

    def layers(s):
        t0, t1 = g.bar_start(s), g.bar_start(s + n + 2)
        # (harmony layers only: a low-pass hardly changes a bass line)
        return [l for l in harmony(ctx, s, s + n + 2)
                if sounding_in(ctx, l, s, s + n + 2) >= 0.75 * (n + 2) and ctx.can_ramp(l, "cutoff", t0, t1)
                and level_at(ctx, l, "cutoff", t0, 1.0) > 0.8]  # (an open filter: there is something to close)

    got = take(st, windows(run, ctx, reg, n + 2, lead=0, tail=2, ok=lambda sec, s: bool(layers(s))))
    if got is None:
        return run.skip(st, "no_window")
    _, s = got
    lids = layers(s)[:3]
    lo = float(st.rng.uniform(0.25, 0.45))
    for lid in lids:  # down from where the filter stands and back to exactly there
        top = level_at(ctx, lid, "cutoff", g.bar_start(s), 1.0)
        ctx.gradual(lid, "timbre", "cutoff", g.bar_start(s), g.bar_start(s + 2), top, lo, fields=_mark(st))
        ctx.gradual(lid, "timbre", "cutoff", g.bar_start(s + 2), g.bar_start(s + n + 2), lo, top, fields=_mark(st))
    run.note(st, ctx, s + 2, s + n + 2, touch=(s, s + n + 2), layers=lids, cutoff_from=round(lo, 3), outcome="stays_open")


# ── decoy_fill ───────────────────────────────────────────────────────────────


def _fill(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """A written drum fill in a bar that is not the last of its phrase; no crash follows."""
    from gen.compose.drums import _written_fill

    drums = lambda b: [l for l in sounding(ctx, b, b + 1) if l.startswith("drums.")]  # noqa: E731

    def ok(sec, s):
        return any(l in drums(s) for l in ("drums.snare", "drums.clap")) and drums(s + 1) \
            and all(clean(ctx, l, s - 1, s + 2) for l in drums(s) + drums(s + 1))

    got = take(st, [(sec, s + k) for sec, s in windows(run, ctx, reg, 1, lead=1, tail=2)
                    for k in range(max(1, sec.phrase_len - 1)) if (s + k) > sec.start_bar and s + k + 2 < sec.start_bar + sec.n_bars
                    and run.free(s + k, s + k + 1) and device_free(reg, s + k, s + k + 2) and ok(sec, s + k)])
    if got is None:
        return run.skip(st, "no_bar")
    _, bar = got
    main, ctx.rng = ctx.rng, st.rng  # the fill writer draws from the scenario's stream, not the track's
    try:
        done = _written_fill(ctx, bar, bool(ctx.meta_info.get("live_drums")))
    finally:
        ctx.rng = main
    if not done:
        return run.skip(st, "no_fill")
    crash = ctx.parts.get("drums.crash")
    if crash is not None and bar + 1 in crash.bars:
        crash.clear(bar + 1)
    pos = min(e.pos for l, p in ctx.parts.items() if l.startswith("drums.") for e in p.bars.get(bar, []) if "fill" in e.tags)
    run.note(st, ctx, bar, bar + 1, pos0=pos, touch=(bar, bar + 2), has_fill=True, outcome="same_groove",
             layers=[l for l in drums(bar) if "fill" in ctx.parts[l].dev[bar]])


# ── Catalogue ────────────────────────────────────────────────────────────────

NEEDS = "skip `gradual_start` events with `tension == false` in tension.devices (they rise, but are no device)"

register(Scn(
    "decoy_mix_move", "decoy", ALL, "not_tension",
    practice="a mix move: a pad, guitar or keyboard is brought up in the mix during a verse or groove and stays louder",
    how="`gain_db` of one harmony layer 0 -> +4..7 dB over 4 or 8 bars starting and ending in the middle of a phrase, "
        "held to the end of the section (param `bars`)",
    labels="gradual `gain_db` (rising) with `tension: false`, `scenario`; event `scenario` with `rise_db`, outcome `plateau`",
    needs=NEEDS, apply=_mix_move, pairable=True))

register(Scn(
    "decoy_swell", "decoy", ALL, "not_tension",
    practice="a crescendo that subsides again: a band or a programmed part leaning into the middle of a phrase and "
             "coming back (phrasing dynamics, not a build)",
    how="every layer gets louder and comes back over one phrase, peak in the middle of the phrase: `gain_db` 0 -> +3..5 dB "
        "-> 0 and velocities x1 -> x1.15..1.3 -> x1",
    labels="per layer gradual `gain_db` and `velocity` up then down, all `tension: false`; event `scenario` with `rise_db`, "
           "`rise_factor`, `peak_bar`",
    needs=NEEDS + "; the falling half is a falling ramp without device (today: output `fade`) - probably not wanted there either",
    apply=_swell, pairable=True))

register(Scn(
    "decoy_filter", "decoy", ALL, "not_tension",
    practice="filter play inside a groove: the producer / DJ closes the low-pass and opens it slowly without a "
             "section change following",
    how="`cutoff` of up to three harmony layers 1 -> 0.25..0.45 over 2 bars, then back to 1 over 4-16 bars; the "
        "opening ends 2 bars into a phrase (param `bars`)",
    labels="gradual `cutoff` falling then rising, both `tension: false`; the occurrence spans the rising part",
    needs=NEEDS, apply=_filter, pairable=True))

register(Scn(
    "decoy_fill", "decoy", ALL, "not_tension",
    practice="a fill that leads nowhere: a drummer's or programmer's fill inside a phrase, the groove simply continues",
    how="a written snare / tom / kick-snare fill on the last 1-2 beats of a bar that is not the last of its phrase; "
        "no crash, no arrangement change after it",
    labels="deviation `fill` (as any fill); event `scenario` with `has_fill`",
    needs="nothing: fills that do not end a phrase are already ornament in tension.boundary_fills", apply=_fill, pairable=True))
