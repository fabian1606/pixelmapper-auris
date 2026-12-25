"""Scenario family `meter`: feel, meter and tempo.

  halftime_feel / doubletime_feel   4 or 8 bars of a section in half-time / double-time feel
  meter_34 / meter_68               the whole track in 3/4 or 6/8 (pop, band)
  tempo_ramp                        the tempo moves by 5-10 % over 4 bars and stays there
  rubato_intro                      a free-time intro on one instrument (and the voice)

Feel changes are pattern switches of the drums (the beat grid does not change); tempo scenarios
bend the beat times themselves, so every label time (beats, bars, notes) follows exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose import tension_drums as D
from gen.compose.drums import _ev
from gen.compose.part import ACCENT
from gen.compose.rand import pick
from gen.compose.sc_decoy import take, windows
from gen.compose.scenario import ALL, Scn, St, register
from gen.compose.scenario_tools import clean, drop_ramps, sounding, warp

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry


# ── Feel changes ─────────────────────────────────────────────────────────────


def _feel_window(run: "Run", st: St, ctx: "Ctx", reg: "Registry"):
    """A 4- or 8-bar window inside a section in which kick and snare (or clap) play plain bars."""
    if ctx.params.ts != (4, 4) or "drums.kick" not in ctx.parts:
        return None
    back = next((l for l in ("drums.snare", "drums.clap") if l in ctx.parts), None)
    n = int(st.params.get("bars", pick(st.rng, [4, 8])))

    def ok(sec, s):
        # Kick and backbeat play throughout and are plain in the two bars before and after (the
        # switch into and out of the feel is then a switch between established patterns).
        return back is not None and all(ctx.parts[l].bars.get(b) for l in ("drums.kick", back) for b in range(s - 2, s + n + 2)) \
            and all(clean(ctx, l, s - 1, s) and clean(ctx, l, s + n, s + n + 1) for l in ("drums.kick", back))

    got = take(st, windows(run, ctx, reg, n, lead=4, tail=2, ok=ok))
    return None if got is None else (got[1], n, back)


def _halftime(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Kick on 1, backbeat on 3, the cymbal in quarters; back to the old groove after the window."""
    got = _feel_window(run, st, ctx, reg)
    if got is None or got[2] != "drums.snare":
        return run.skip(st, "no_window")
    s, n, _ = got
    lids = D.halftime(ctx, s, s + n)
    if not lids:
        return run.skip(st, "no_kit")
    run.note(st, ctx, s, s + n, layers=lids, feel="half")


def _doubletime(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Kick on every beat, backbeat on every off-beat; back to the old groove after the window."""
    got = _feel_window(run, st, ctx, reg)
    if got is None:
        return run.skip(st, "no_window")
    s, n, back = got
    role = back.split(".")[1]
    for bar in range(s, s + n):
        ctx.parts["drums.kick"].put(bar, [_ev("kick", float(k), ACCENT if k % 2 == 0 else 1) for k in range(4)], "double:kick@0")
        ctx.parts[back].put(bar, [_ev(role, k + 0.5, ACCENT) for k in range(4)], f"double:{role}@0")
        ctx.parts["drums.kick"].dev[bar], ctx.parts[back].dev[bar] = [], []
    run.note(st, ctx, s, s + n, layers=["drums.kick", back], feel="double")


# ── Meter ────────────────────────────────────────────────────────────────────


def _meter(ts: tuple[int, int]):
    """Apply stage of a forced time signature: record it (the track was composed in it)."""
    def fn(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
        if tuple(ctx.params.ts) != ts:
            return run.skip(st, "meter_not_applied")
        run.note(st, ctx, 0, ctx.n_bars, time_signature=list(ts), tempo_bpm=round(ctx.params.bpm, 2))
        run.claims.pop()  # (the whole track: other scenarios may still use its bars)

    return fn


# ── Tempo ────────────────────────────────────────────────────────────────────


def _ramp_warp(run: "Run", st: St, grid, params, sections: list, tempo_events: list):
    """Tempo x (1 + rel) reached over 4 bars inside a section and kept to the end of the track."""
    cands = [s for s in sections[1:-1] if s.n_bars >= 8 and "sc" not in s.flags and s.state != "buildup"]
    if not cands:
        run.skip(st, "no_long_section")
        return grid
    sec = cands[int(st.rng.integers(len(cands)))]
    n = 4
    s = sec.start_bar + (4 if sec.n_bars >= 12 else 2)  # (the ramp ends at least 2 bars before the section does)
    rel = float(st.rng.choice([-1.0, 1.0]) * st.rng.uniform(0.05, 0.10))
    bpb = grid.bpb
    u = np.clip((np.arange(grid.n_bars * bpb) - s * bpb + 1) / (n * bpb), 0.0, 1.0)  # 0 before, 1 after the ramp
    tempo_events.append({"type": "tempo_ramp", "bar": s, "bar_end": s + n, "rel": rel})
    st.data.update(s=s, n=n, rel=rel)
    return warp(grid, 1.0 / (1.0 + rel * u))


def _ramp_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Record the ramp with the tempo before and after it."""
    s, n = st.data["s"], st.data["n"]
    bpm = lambda bar: 60.0 * ctx.params.bpb / ctx.grid.bar_len(bar)  # noqa: E731
    run.note(st, ctx, s, s + n, rel=round(st.data["rel"], 4), bpm_from=round(bpm(s - 1), 2), bpm_to=round(bpm(s + n), 2),
             outcome="new_tempo_stays")
    run.claims.pop()  # (tempo only: the bars stay free for other scenarios)


def _rubato_warp(run: "Run", st: St, grid, params, sections: list, tempo_events: list):
    """Free time over the intro: the beat length swings by +-12..25 %, phrase ends are held."""
    sec = sections[0]
    if sec.kind != "intro" or sec.n_bars < 2:
        run.skip(st, "no_intro")
        return grid
    n = min(sec.n_bars, 8)
    bpb = grid.bpb
    depth = float(st.rng.uniform(0.12, 0.25))
    i = np.arange(n * bpb)
    f = 1.0 + depth * (0.6 * np.sin(2 * np.pi * i / (2.0 * bpb) + st.rng.uniform(0, 2 * np.pi))
                       + 0.4 * np.interp(i, np.arange(0, n * bpb + bpb, bpb), st.rng.uniform(-1, 1, n + 1)))
    for bar in range(1, n, 2):  # the last beat of every second bar is held (a breath)
        f[(bar + 1) * bpb - 1] *= float(st.rng.uniform(1.3, 1.8))
    f[-1] *= float(st.rng.uniform(1.2, 1.6))
    factor = np.ones(grid.n_bars * bpb)
    factor[:n * bpb] = np.clip(f, 0.7, 2.6)
    tempo_events.append({"type": "rubato", "bar": 0, "bar_end": n, "depth": depth})
    st.data.update(n=n, depth=depth)
    return warp(grid, factor)


def _rubato_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """Nobody keeps time in free time: one accompanying instrument and the voices only."""
    n = st.data["n"]
    pitched = [l for l in ctx.on if l in ctx.parts and ctx.parts[l].pitched and not l.startswith(("vocal.", "bass."))]
    main = next((l for l in ("keys.piano", "guitar.strum", "guitar.rhythm", "keys.pad", "keys.chords", "keys.organ") if l in pitched),
                pitched[0] if pitched else None)
    if main is None:
        return run.skip(st, "no_accompaniment")
    gone = [l for l in ctx.on if l != main and not l.startswith("vocal.")]
    for lid in gone:
        ctx.on[lid][:n] = False
    ctx.on[main][:n] = True
    t1 = ctx.grid.bar_start(n)
    drop_ramps(ctx, lambda lid, prm, a, b: lid in gone and a < t1 - 1e-6)
    st.data["main"] = main


def _rubato_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Remove what still sounds besides the instrument and the voices; record the tempo range."""
    n, main = st.data["n"], st.data["main"]
    for lid, part in ctx.parts.items():
        if lid != main and not lid.startswith("vocal."):
            for bar in range(n):
                part.clear(bar)
    beats = np.diff(ctx.grid.beat_times[:n * ctx.params.bpb + 1])
    run.note(st, ctx, 0, n, depth=round(st.data["depth"], 3), layers=sounding(ctx, 0, n), bpm_min=round(60.0 / beats.max(), 1),
             bpm_max=round(60.0 / beats.min(), 1))


# ── Catalogue ────────────────────────────────────────────────────────────────

register(Scn(
    "halftime_feel", "meter", ALL, "neutral",
    practice="a half-time feel for a few bars (the backbeat moves to beat 3), then back to the full-time groove",
    how="4 or 8 bars inside a section: kick on 1, snare on 3, the cymbal in quarters, other drums rest (`half:` "
        "patterns); tempo and beat grid stay",
    labels="`pattern_switch` of the drum layers into and out of `half:<role>`; no tension device (it is no bridge "
           "before a chorus); event `scenario` feel `half`",
    needs="nothing new; beat / downbeat targets do not change with the feel", apply=_halftime, pairable=True,
    excludes=("doubletime_feel",)))

register(Scn(
    "doubletime_feel", "meter", ALL, "neutral",
    practice="a double-time feel for a few bars (kick on every beat, backbeat on the off-beats), then back",
    how="4 or 8 bars inside a section: kick on all four beats, snare / clap on every off-beat (`double:` patterns)",
    labels="`pattern_switch` of kick and snare / clap into and out of `double:<role>`; event `scenario` feel `double`",
    needs="nothing new", apply=_doubletime, pairable=True, excludes=("halftime_feel",)))

register(Scn(
    "meter_34", "meter", ("pop", "band"), "neutral",
    practice="songs in 3/4 (waltz time; about 2 % of chart songs)",
    how="the template's time signature is forced to 3/4 (written drum patterns, comping and forms of that meter)",
    labels="`track.time_signature` [3, 4], 3 beats per bar everywhere", needs="nothing new",
    apply=_meter((3, 4)), force_ts=(3, 4), excludes=("meter_68",)))

register(Scn(
    "meter_68", "meter", ("pop", "band"), "neutral",
    practice="songs in 6/8 (ballads, about 1-4 % of chart songs)",
    how="the template's time signature is forced to 6/8: two counted dotted-quarter beats per bar at 38-72 BPM",
    labels="`track.time_signature` [6, 8], 2 counted beats per bar, tatum 6", needs="nothing new",
    apply=_meter((6, 8)), force_ts=(6, 8), excludes=("meter_34",)))

register(Scn(
    "tempo_ramp", "meter", ("pop", "band", "hiphop"), "not_tension",
    practice="a band (or a tempo automation) getting faster or slower over a few bars and staying there",
    how="from 4 bars into a section the tempo moves by +-5..10 % over 4 bars; the rest of the track keeps the new tempo",
    labels="event `tempo_ramp` {bar, bar_end, rel}; `beats.t` / `beats.bpm` exact; no tension device (the ramp ends on a "
           "plateau inside a section)",
    needs="nothing new for the targets (they are in seconds); the +-8 % tempo augmentation of training stacks on top",
    warp=_ramp_warp, apply=_ramp_apply))

register(Scn(
    "rubato_intro", "meter", ("pop", "band"), "neutral",
    practice="a free-time intro: piano or guitar (and voice) without a steady pulse before the band comes in",
    how="the beat lengths of the intro (up to 8 bars) swing by +-12..25 % with held phrase ends; only one accompanying "
        "instrument and the voices play there",
    labels="event `rubato` {bar, bar_end, depth}; `beats.t` exact (uneven); the other layers enter at the end of the intro",
    needs="nothing new; beat targets inside the span are exact but not periodic - consider masking the beat loss there",
    warp=_rubato_warp, arrange=_rubato_arrange, apply=_rubato_apply))
