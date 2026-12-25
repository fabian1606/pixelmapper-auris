"""Scenario family `outcome`: builds whose outcome is not the expected drop.

  fakeout_drop        the build ends, one bar of silence, the drop comes a bar late
  anti_drop           the build leads into a sparser, quieter section
  cut_off_build       a build-up in the middle of a groove that falls back into the same groove
  double_build        the build starts again from the bottom before the real drop
  drop_without_build  the drop comes straight out of the break, nothing announces it

They work on build-up SECTIONS (state `buildup` followed by a section with `drop`), which club
tracks always have and pop tracks often; the section list is edited before the time grid, so
rolls, risers, filters, arrangement and labels follow as for any other section. Sections a
scenario touched carry the flag `sc` plus its own flag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.rand import chance, pick
from gen.compose.scenario import CLUB, Scn, St, register
from gen.compose.scenario_tools import (base_name, clear_fills, clear_oneshots, clone_section, drop_ramps, hole, phrase_of,
                                        reflow, sounding, truncate_ramps)

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry

BUILD_GENRES = CLUB + ("pop",)


def build_pair(run: "Run", st: St, sections: list, min_bars: int = 2):
    """A build-up section followed by a drop that no scenario uses yet: (index, build, drop)."""
    cands = [i for i in range(len(sections) - 1) if sections[i].state == "buildup" and sections[i + 1].drop
             and sections[i].n_bars >= min_bars and "sc" not in sections[i].flags and "sc" not in sections[i + 1].flags]
    if not cands:
        run.skip(st, "no_buildup_before_drop")
        return None
    i = int(pick(st.rng, cands))
    return i, sections[i], sections[i + 1]


# ── fakeout_drop ─────────────────────────────────────────────────────────────


def _fakeout_plan(run: "Run", st: St, params, sections: list) -> None:
    """The build-up gets one more bar (the drop comes a bar later than the phrase promises)."""
    got = build_pair(run, st, sections, min_bars=4)
    if got is None:
        return
    _, build, drop = got
    build.n_bars += 1
    build.flags.update({"sc", "fakeout"})
    drop.flags.add("sc")
    reflow(sections)
    st.data["build"] = build


def _fakeout_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Everything is silent in the added bar; rolls, risers and filters end where it starts."""
    build = st.data["build"]
    bar = build.start_bar + build.n_bars - 1
    done = hole(ctx, list(ctx.parts), bar, 0.0, ctx.params.bar_beats, resume=False)  # (every layer: a riser may be held for bars)
    truncate_ramps(ctx, ctx.grid.bar_start(bar))
    music = [l for l in done if not l.startswith("fx.")] or done
    if not reg.add("stop", bar, bar + 1, music, detail="fakeout"):
        return run.skip(st, "nothing_to_silence")
    run.note(st, ctx, bar, bar + 1, layers=music, build_bars=build.n_bars - 1, strength=reg.devices[-1]["strength"],
             outcome="drop_one_bar_late", polarity="tension")


# ── anti_drop ────────────────────────────────────────────────────────────────

SPARSE = (("kick_bass", ("drums.kick", "bass.main", "bass.sub")), ("bass_hat", ("bass.main", "drums.hat_closed", "drums.shaker")),
          ("pads", ("keys.pad", "keys.chords", "keys.piano", "vocal.lead")))


def _anti_plan(run: "Run", st: St, params, sections: list) -> None:
    """The section after the build is no drop: lower energy, state groove."""
    got = build_pair(run, st, sections)
    if got is None:
        return
    _, build, drop = got
    drop.drop, drop.state, drop.energy = False, "groove", float(min(drop.energy, 0.45))
    drop.flags.update({"sc", "anti_drop"})
    build.flags.add("sc")
    st.data["sec"] = drop


def _anti_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """Only two or three layers play in the first bars of the section."""
    sec = st.data["sec"]
    a = sec.start_bar
    k = 8 if sec.n_bars >= 16 else max(2, sec.n_bars // 2)
    live = [l for l, arr in ctx.on.items() if arr[a:a + k].any() and not l.startswith("fx.") and l != "drums.crash"]
    opts = [(name, [l for l in lids if l in live]) for name, lids in SPARSE]
    opts = [(name, lids) for name, lids in opts if lids]
    name, keep = opts[int(st.rng.integers(len(opts)))] if opts else ("first", live[:2])
    for lid in live:
        if lid not in keep:
            ctx.on[lid][a:a + k] = False
    st.data.update(k=k, keep=keep, detail=name)


def _anti_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Record how much thinner the section starts than the build ended."""
    sec = st.data["sec"]
    a, k = sec.start_bar, st.data["k"]
    for lid, part in ctx.parts.items():  # (drums of a live kit follow the kick; nothing else may sneak in)
        if lid not in st.data["keep"] and not part.oneshot:
            for bar in range(a, a + k):
                part.clear(bar)
    before, after = sounding(ctx, a - 1, a), sounding(ctx, a, a + 1)
    if not after or len(after) >= len(before):
        return run.skip(st, "not_sparser")
    run.note(st, ctx, a, a + k, layers=after, detail=st.data["detail"], layers_before=len(before), layers_after=len(after),
             outcome="sparser_section", polarity="neutral")


# ── cut_off_build ────────────────────────────────────────────────────────────


def _cut_plan(run: "Run", st: St, params, sections: list) -> None:
    """Split a long groove: groove, short build-up, the same groove again (no drop)."""
    cands = [i for i in range(1, len(sections) - 1) if sections[i].kind in ("groove", "drop") and sections[i].n_bars >= 16
             and "sc" not in sections[i].flags]
    if not cands:
        return run.skip(st, "no_long_groove")
    i = int(pick(st.rng, cands))
    sec = sections[i]
    n = sec.n_bars
    n1 = 16 if n >= 32 else 8
    nb = int(pick(st.rng, [4, 8])) if n >= 24 else 4
    n2 = max(8, n - n1 - nb)
    flags = {"sc", "cut_build"} | ({"build_roll"} if chance(st.rng, 0.7) else set())
    build = clone_section(sec, name="buildup", kind="buildup", n_bars=nb, state="buildup", drop=False, flags=flags,
                          energy=0.7, phrase_len=phrase_of(nb, True))
    back = clone_section(sec, n_bars=n2, drop=False, state="groove", flags=(sec.flags - {"dj"}) | {"sc", "return"},
                         phrase_len=phrase_of(n2, True))
    sec.n_bars, sec.phrase_len = n1, phrase_of(n1, True)
    sec.flags.add("sc")
    sections[i + 1:i + 1] = [build, back]
    reflow(sections)
    st.data.update(build=build, back=back)


def _cut_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """No impact where the groove returns; record how much of the groove is the same as before."""
    build, back = st.data["build"], st.data["back"]
    a, b = build.start_bar, back.start_bar
    clear_oneshots(ctx, b, b + 1, lids=("fx.impact",))
    both = [l for l in sounding(ctx, b, b + 1) if l in sounding(ctx, a - 1, a)]
    same = [l for l in both if base_name(ctx.parts[l].rhythm[b]) == base_name(ctx.parts[l].rhythm[a - 1])]
    run.note(st, ctx, a, b, touch=(a, b + 1), build_bars=build.n_bars, layers=sounding(ctx, a, b),
             same_groove=round(len(same) / max(1, len(both)), 2), outcome="returns_to_groove", polarity="tension")


# ── double_build ─────────────────────────────────────────────────────────────


def _double_plan(run: "Run", st: St, params, sections: list) -> None:
    """A second build-up section right after the first; only the second one is followed by the drop."""
    got = build_pair(run, st, sections, min_bars=4)
    if got is None:
        return
    i, first, drop = got
    second = clone_section(first, n_bars=int(pick(st.rng, [4, 8])), flags=first.flags | {"sc", "second_build"})
    second.phrase_len = phrase_of(second.n_bars, params.genre in CLUB)
    first.flags.update({"sc", "first_build"})
    drop.flags.add("sc")
    sections.insert(i + 1, second)
    reflow(sections)
    st.data.update(first=first, second=second)


def _double_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Label what is left of the first build while the second starts again (hold `carry`)."""
    first, second = st.data["first"], st.data["second"]
    a, b = second.start_bar, second.start_bar + second.n_bars
    if not reg.add("carry", a, b, sounding(ctx, a, b), detail="double_build"):
        return run.skip(st, "second_build_empty")
    run.note(st, ctx, first.start_bar, b, first_bars=first.n_bars, second_bars=second.n_bars, restart_bar=a,
             strength=reg.devices[-1]["strength"], outcome="drop_after_second_build", polarity="tension")


# ── drop_without_build ───────────────────────────────────────────────────────


def _nobuild_plan(run: "Run", st: St, params, sections: list) -> None:
    """Remove the build-up section before a drop."""
    got = build_pair(run, st, sections)
    if got is None:
        return
    i, build, drop = got
    if i == 0:
        return run.skip(st, "build_is_first_section")
    sections.pop(i)
    drop.flags.update({"sc", "no_build"})
    reflow(sections)
    st.data["sec"] = drop
    run.own(drop)


def _nobuild_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """No layer sneaks in during the last bars before the drop (early entries are taken back)."""
    b = st.data["sec"].start_bar
    lo = ctx.section_of(b - 1).start_bar
    for lid, arr in ctx.on.items():
        r = b
        while r > lo and arr[r - 1]:
            r -= 1
        if arr[b] and lo < r < b and b - r <= 4:
            arr[r:b] = False
            drop_ramps(ctx, lambda l, prm, t0, t1, lid=lid: l == lid and prm == "gain_db" and t0 >= ctx.grid.bar_start(r) - 1e-6
                       and t1 <= ctx.grid.bar_start(b) + 1e-6)


def _nobuild_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Remove fills, sweeps and rising ramps that end on the drop."""
    sec = st.data["sec"]
    b = sec.start_bar
    tb = ctx.grid.bar_start(b)
    clear_fills(ctx, b - 1, b)
    clear_oneshots(ctx, max(0, b - 8), b, lids=("fx.riser", "fx.sweep"))
    drop_ramps(ctx, lambda lid, prm, t0, t1: abs(t1 - tb) < 1e-3 and prm in ("cutoff", "hpf", "gain_db", "riser", "sweep"))
    left = [d["device"] for d in reg.devices if d["bar_end"] == b]
    run.note(st, ctx, b, b + min(4, sec.n_bars), touch=(max(0, b - 8), b + 1), devices_before=left, layers=sounding(ctx, b, b + 1),
             layers_before=len(sounding(ctx, b - 1, b)), outcome="drop_unannounced", polarity="neutral")


# ── Catalogue ────────────────────────────────────────────────────────────────

register(Scn(
    "fakeout_drop", "outcome", BUILD_GENRES, "tension",
    practice="the fake-out: the build-up reaches its end, everything stops for a bar, and the drop lands a bar later "
             "than the phrase promised",
    how="the build-up section is one bar longer; in that bar every layer is silent (ringing notes cut), roll, riser "
        "and filter ramps end where the silence starts",
    labels="section state `buildup` (flags `fakeout`) to the drop; `tension_device` stop (hold, detail `fakeout`) over "
           "the silent bar, release = the drop; frame state `silence` in the bar; deviation `omit`",
    needs="nothing new (the `build` device of the section already runs to the drop, the stop adds to it); the old frame "
          "label `tension` is 0 in the silence and must not be used",
    plan=_fakeout_plan, apply=_fakeout_apply, pairable=True))

register(Scn(
    "anti_drop", "outcome", BUILD_GENRES, "neutral",
    practice="the anti-drop / minimal drop: after the build the track gets smaller, not bigger (kick and bass alone, "
             "or pads and voice), the full groove follows 8 bars later",
    how="the section after the build-up starts with two or three layers only for 8 bars (half of a short section); "
        "it is no `drop` in the labels: state groove, energy <= 0.45, flag `anti_drop`",
    labels="tension of the build-up as usual, its release at the section start; many `layer_leave`, few `layer_enter`; "
           "no `drop` event, `bars_to_drop` = -1 in the build-up",
    needs="nothing new; a check that `release` does not depend on a `drop` event",
    plan=_anti_plan, arrange=_anti_arrange, apply=_anti_apply))

register(Scn(
    "cut_off_build", "outcome", CLUB, "tension",
    practice="a build inside a groove that leads back to the same groove: the tease before the real break / drop",
    how="a groove or drop section of >= 16 bars is split into groove (8 or 16 bars), build-up (4 or 8 bars, mostly "
        "with roll), and the same section kind again without drop and without impact",
    labels="section state `buildup` (flag `cut_build`), next section flag `return`, no `drop` event; `same_groove` = "
           "share of layers that return with their old pattern",
    needs="nothing new: the build-up is tension, its end a release (small pay-off). `buildup_start.t_drop` is the "
          "section end although no drop follows",
    plan=_cut_plan, apply=_cut_apply))

register(Scn(
    "double_build", "outcome", BUILD_GENRES, "tension",
    practice="the double build: roll and riser reach their top, start again from the bottom and only then the drop comes",
    how="a second build-up section (4 or 8 bars) follows the first, each with its own roll / riser / filter ramps",
    labels="two sections with state `buildup` (flags `first_build`, `second_build`); `tension_device` carry (hold, "
           "0.3 x share) over the second: tension does not fall to 0 at the restart",
    needs="`carry` is an ordinary `tension_device` (hold); with it the release at the restart has a small salience",
    plan=_double_plan, apply=_double_apply))

register(Scn(
    "drop_without_build", "outcome", BUILD_GENRES, "neutral",
    practice="the drop straight out of the break (or the chorus straight out of the verse): no roll, no riser, the "
             "full groove is simply there",
    how="the build-up section before a drop is removed; fills, sweeps, risers, early entries and rising ramps that "
        "would end on the drop are taken out",
    labels="section with `drop` and flag `no_build`, `drop` event, no tension device before it (`devices_before` "
           "lists what the arrangement still stops there)",
    needs="nothing new; tension must be about 0 before this drop, `release` absent, `enter` large",
    plan=_nobuild_plan, arrange=_nobuild_arrange, apply=_nobuild_apply))
