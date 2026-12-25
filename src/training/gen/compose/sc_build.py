"""Scenario family `build`: real tension, carried in unusual ways.

  drumless_build        a build without any drums: pads, keys, guitars and voices alone
  single_device_build   a chorus entry prepared by exactly one device
  stacked_build         a chorus entry prepared by many devices at once
  slow_build            a ramp over 16-32 bars (filter, level, arrangement growth) into a section

All of them end at a release point (a section start) and are labelled with the `tension_device`
events of tension.py, so the pattern targets need nothing new for them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose import tension_drums as D
from gen.compose import tension_tools as T
from gen.compose.melody import RANGE
from gen.compose.rand import chance, pick
from gen.compose.scenario import ALL, SONG, Scn, St, register
from gen.compose.scenario_tools import CORE, clear_fills, clear_oneshots, sounding

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry

MAIN = ("chorus", "drop")


# ── Shared: finding a chorus / drop entry ────────────────────────────────────


def main_entries(sections: list) -> list[int]:
    """Indices of sections that enter a chorus / drop from another kind of section."""
    return [i for i in range(1, len(sections)) if sections[i].kind in MAIN and sections[i - 1].kind not in MAIN]


def own_entry(run: "Run", st: St, sections: list, min_prev: int = 3) -> None:
    """Plan stage: reserve one chorus entry without a build-up section before it (the tension
    recipes then leave it to the scenario)."""
    cands = [i for i in main_entries(sections) if sections[i - 1].state != "buildup" and sections[i - 1].n_bars >= min_prev
             and sections[i] not in run.owned]
    if not cands:
        return run.skip(st, "no_chorus_entry")
    nxt = sections[int(pick(st.rng, cands))]
    st.data["nxt"] = nxt
    run.own(nxt)


def device_free(reg: "Registry", b0: int, b1: int) -> bool:
    """True when no labelled tension device touches bars [b0, b1)."""
    return not any(d["bar"] < b1 and d["bar_end"] > b0 for d in reg.devices)


def entry_bar(run: "Run", st: St, ctx: "Ctx", reg: "Registry", n: int) -> int | None:
    """Apply stage: the bar of the chorus entry to write at: the reserved one, or (when the
    arrangement already stops there) another one that carries no device in its last `n` bars."""
    secs = ctx.sections
    first = st.data["nxt"]
    order = [first] + [secs[i] for i in main_entries(secs) if secs[i] is not first and secs[i - 1].state != "buildup"]
    for nxt in order:
        b = nxt.start_bar
        prev = ctx.section_of(b - 1)
        k = min(n, prev.n_bars - 1)
        if k >= 1 and device_free(reg, b - k, b) and run.free(b - k, b) and sounding(ctx, b - k, b):
            return b
    return None


def fit(st: St, ctx: "Ctx", b: int, opts: list[int]) -> int:
    """A span length from `opts` that leaves a bar of the previous section untouched."""
    room = ctx.section_of(b - 1).n_bars - 1
    ok = [o for o in opts if o <= room]
    return int(pick(st.rng, ok)) if ok else max(1, room)


def harmony(ctx: "Ctx", b0: int, b1: int) -> list[str]:
    """Pitched layers but bass and voices with notes in bars [b0, b1)."""
    return [l for l in T.pitched_at(ctx, b0, b1, vocals=False) if not l.startswith("bass.")]


# ── drumless_build ───────────────────────────────────────────────────────────


def _drumless_plan(run: "Run", st: St, params, sections: list) -> None:
    """Club (and pop with a build-up section): a build-up section without its roll; songs: a
    chorus entry reserved for the scenario."""
    builds = [i for i in range(len(sections) - 1) if sections[i].state == "buildup" and sections[i].n_bars >= 2
              and "sc" not in sections[i].flags]
    if builds and (params.genre not in SONG or run.pair is None):
        sec = sections[int(pick(st.rng, builds))]
        sec.flags.discard("build_roll")
        sec.flags.update({"sc", "drumless"})
        st.data["sec"] = sec
    elif params.genre in SONG:
        own_entry(run, st, sections, min_prev=5)
    else:
        run.skip(st, "no_buildup_section")


def _drumless_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """Build-up section variant: no drum layer is arranged in the section; something pitched is."""
    sec = st.data.get("sec")
    if sec is None:
        return
    a, b = sec.start_bar, sec.start_bar + sec.n_bars
    for lid, arr in ctx.on.items():
        if lid.startswith("drums."):
            arr[a:b] = False
    rest = [l for l in ctx.on if not l.startswith(("drums.", "fx."))]
    if rest and not any(ctx.on[l][a:b].any() for l in rest):
        best = next((l for l in ("keys.pad", "keys.chords", "synth.arp", "keys.piano", "bass.main") if l in rest), rest[0])
        ctx.on[best][a:b] = True


def _drumless_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Write the drumless build and its devices."""
    rng = st.rng
    sec = st.data.get("sec")
    devices: list[str] = []
    if sec is not None:  # a build-up section played without drums
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        for lid, part in ctx.parts.items():
            if lid.startswith("drums."):
                for bar in range(a, b):
                    part.clear(bar)
        lids = T.pitched_at(ctx, a, b)
        if not lids:
            return run.skip(st, "nothing_pitched")
        if reg.add("filter_open", a, b, T.filter_ramp(ctx, reg.next, harmony(ctx, a, b), a, b, float(rng.uniform(0.2, 0.4)), 1.0)):
            devices.append("filter_open")
        if reg.add("crescendo", a, b, T.crescendo(ctx, reg.next, lids, a, b, float(rng.uniform(0.72, 0.85)), float(rng.uniform(1.1, 1.22)))):
            devices.append("crescendo")
        devices += [f"fx:{l.split('.')[1]}" for l in sounding(ctx, a, b, fx=True) if l.startswith("fx.")]
        run.note(st, ctx, a, b, detail="buildup_section", devices=devices, layers=lids, release=ctx.section_of(min(b, ctx.n_bars - 1)).kind)
        return
    b = entry_bar(run, st, ctx, reg, 4)
    if b is None:
        return run.skip(st, "no_clean_entry")
    n = fit(st, ctx, b, [4, 8])
    b0 = b - n
    voices = [l for l in ("vocal.lead", "vocal.double", "vocal.hook") if l in ctx.parts and ctx.parts[l].bars.get(b - 1)]
    harm = harmony(ctx, b0, b)
    if not harm and not voices:
        return run.skip(st, "nothing_pitched")
    # "voice": everything but the voice and one harmony layer rests (a cappella / breakdown build);
    # "harmony": drums and bass rest, pads / keys / guitars carry the build.
    detail = "voice" if voices and (not harm or chance(rng, 0.4)) else "harmony"
    gone = T.drums_at(ctx, b0, b) + [l for l in ("bass.main", "bass.sub") if l in ctx.parts]
    if detail == "voice":
        gone += harm[1:]
    clear_oneshots(ctx, b0, b)
    if reg.add("strip", b0, b, T.strip(ctx, gone, b0, b), detail="drumless"):
        devices.append("strip")
    keep = T.pitched_at(ctx, b0, b)
    sung = [l for l in voices if ctx.styles.get("vocal.lead") == "vocal" or l != "vocal.lead"]
    if sung and reg.add("vocal_climb", b - min(n, 4), b, T.vocal_climb(ctx, reg.next, sung, b - min(n, 4), b, int(pick(rng, [2, 3, 4])),
                                                                     RANGE["vocal"][1] + 3)):
        devices.append("vocal_climb")
    left = harmony(ctx, b0, b)
    if left and chance(rng, 0.6) and reg.add("filter_open", b0, b, T.filter_ramp(ctx, reg.next, left, b0, b, float(rng.uniform(0.2, 0.4)), 1.0)):
        devices.append("filter_open")
    if reg.add("crescendo", b0, b, T.crescendo(ctx, reg.next, keep, b0, b, float(rng.uniform(0.7, 0.82)), float(rng.uniform(1.12, 1.25)))):
        devices.append("crescendo")
    if len(devices) < 2:
        return run.skip(st, "no_carrier")
    D.crash(ctx, b)
    run.note(st, ctx, b0, b, touch=(b0, b + 1), detail=detail, devices=devices, layers=keep, release=ctx.section_of(b).kind)


# ── single_device_build / stacked_build ──────────────────────────────────────

SINGLE = ("riser", "filter_open", "crescendo", "snare_build", "stop", "vocal_climb")


def _write(ctx: "Ctx", reg: "Registry", st: St, device: str, b: int, n: int) -> str | None:
    """Write one device into the `n` bars before bar `b`; returns its label name or None."""
    rng = st.rng
    b0 = b - n
    if device == "riser":
        lid = next((l for l in ("fx.riser", "fx.sweep") if l in ctx.parts), None)
        name = "riser" if lid == "fx.riser" else "reverse"
        return name if lid and reg.add(name, b0, b, T.riser(ctx, reg.next, b0, b, lid)) else None
    if device == "filter_open":
        ok = reg.add("filter_open", b0, b, T.filter_ramp(ctx, reg.next, harmony(ctx, b0, b), b0, b, float(rng.uniform(0.2, 0.4)), 1.0))
    elif device == "crescendo":
        lids = T.drums_at(ctx, b0, b) + T.pitched_at(ctx, b0, b)
        ok = reg.add("crescendo", b0, b, T.crescendo(ctx, reg.next, lids, b0, b, float(rng.uniform(0.72, 0.85)), float(rng.uniform(1.1, 1.22))))
    elif device == "snare_build":
        if not T.drums_at(ctx, b - 1, b) or not any(l in ctx.parts for l in ("drums.snare", "drums.clap")):
            return None
        k = min(n, 4)
        ok = reg.add("snare_build", b - k, b, D.snare_build(ctx, reg.next, b - k, b))
    elif device == "stop":
        pos = float(pick(rng, [ctx.params.bar_beats / 2, 0.0]))
        lids = T.drums_at(ctx, b - 1, b) + T.pitched_at(ctx, b - 1, b)
        if not sounding(ctx, ctx.section_of(b - 1).start_bar, b - 1):
            return None
        ok = reg.add("stop", b - 1, b, T.cut(ctx, lids, b - 1, pos), pos0=pos)
    elif device == "vocal_climb":
        voices = [l for l in ("vocal.lead", "vocal.double") if l in ctx.parts]
        if not voices or ctx.styles.get("vocal.lead") != "vocal":
            return None
        k = min(n, 4)
        ok = reg.add("vocal_climb", b - k, b, T.vocal_climb(ctx, reg.next, voices, b - k, b, int(pick(rng, [2, 3, 4])), RANGE["vocal"][1] + 3))
    else:
        raise ValueError(f"unknown device {device!r} (expected one of {SINGLE})")
    return device if ok else None


def _entry_prepare(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Choose the chorus entry and clear what already leads into it (a one-bar fill, a sweep):
    done in both variants of a pair, so the device is the only difference."""
    b = entry_bar(run, st, ctx, reg, 4)
    if b is None:
        return run.skip(st, "no_clean_entry")
    st.data["b"] = b
    st.data["n"] = fit(st, ctx, b, [2, 4, 8])
    clear_fills(ctx, b - 1, b)
    clear_oneshots(ctx, b - st.data["n"], b, lids=("fx.riser", "fx.sweep"))


def _single_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Exactly one device before the chorus."""
    b, n = st.data["b"], st.data["n"]
    want = st.params.get("device")
    order = [want] if want else [SINGLE[i] for i in st.rng.permutation(len(SINGLE))]
    for device in order:
        first = len(reg.devices)
        name = _write(ctx, reg, st, device, b, n)
        if name:
            d = reg.devices[first]
            pos0 = ctx.params.bar_beats * (d["bar_end"] - d["bar"] - d["bars"])  # (a stop starts inside its bar)
            run.note(st, ctx, d["bar"], b, pos0=pos0, touch=(d["bar"], b), device=name, strength=d["strength"],
                     release=d["release"])
            return
    run.skip(st, "device_not_possible")


def _stacked_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Many devices at once: riser, filter, level, snare build, bass walk-up, vocal climb, stop."""
    b = st.data["b"]
    n = fit(st, ctx, b, [4, 8])
    first = len(reg.devices)
    names = [x for x in (_write(ctx, reg, st, d, b, n) for d in ("riser", "filter_open", "vocal_climb", "snare_build")) if x]
    if "bass.main" in ctx.parts and reg.add("bass_climb", b - 1, b, T.bass_climb(ctx, reg.next, "bass.main", b - 1, b)):
        names.append("bass_climb")
    if _write(ctx, reg, st, "crescendo", b, n):
        names.append("crescendo")
    if len(names) < 3:
        return run.skip(st, "too_few_devices")
    D.crash(ctx, b)
    peak = 1.0
    for d in reg.devices[first:]:
        peak *= 1.0 - d["strength"]
    run.note(st, ctx, b - n, b, touch=(b - n, b + 1), devices=names, strength=round(1.0 - peak, 3), release=ctx.section_of(b).kind)


# ── slow_build ───────────────────────────────────────────────────────────────


def _slow_plan(run: "Run", st: St, params, sections: list) -> None:
    """A section start that follows at least 16 bars of one section."""
    # (songs: the 16 bars may run through two short sections, e.g. a verse and its pre-chorus)
    cands = [i for i in range(1, len(sections)) if sections[i].start_bar >= 16 and sections[i - 1].state != "buildup"
             and sections[i].kind not in ("outro", "buildup", "break") and sections[i] not in run.owned
             and not any(s.state == "buildup" and s.start_bar >= sections[i].start_bar - 16 for s in sections[:i])]
    one = [i for i in cands if sections[i - 1].n_bars >= 16]
    cands = one or cands
    if not cands:
        return run.skip(st, "no_long_section")
    i = int(pick(st.rng, cands))
    st.data["nxt"] = sections[i]
    st.data["n"] = 32 if sections[i - 1].n_bars >= 32 and chance(st.rng, 0.6) else 16
    st.data["grow"] = run.pair is None and chance(st.rng, 0.6)
    run.own(sections[i])


def _slow_arrange(run: "Run", st: St, ctx: "Ctx") -> None:
    """Very slow arrangement growth: up to three side layers enter a quarter of the span apart."""
    st.data["grown"] = []
    if not st.data["grow"]:
        return
    b, n = st.data["nxt"].start_bar, st.data["n"]
    live = ctx.params.live_drums or ctx.params.genre == "band"
    side = [l for l, arr in ctx.on.items() if arr[b - n:b].all() and l not in CORE and not l.startswith("fx.")
            and l in ctx.parts and not ctx.parts[l].oneshot and not (live and l.startswith("drums."))]
    for k, lid in enumerate([side[i] for i in st.rng.permutation(len(side))[:3]], start=1):
        ctx.on[lid][b - n:b - n + k * (n // 4)] = False
        st.data["grown"].append(lid)


def _slow_apply(run: "Run", st: St, ctx: "Ctx", reg: "Registry") -> None:
    """Filter opening and level rising over the whole span."""
    b, n = st.data["nxt"].start_bar, st.data["n"]
    b0 = b - n
    if not device_free(reg, b0, b) or not run.free(b0, b):
        return run.skip(st, "span_in_use")
    devices = []
    lids = [l for l in harmony(ctx, b0, b) if sum(bool(ctx.parts[l].bars.get(x)) for x in range(b0, b)) >= 0.5 * n]
    if reg.add("filter_open", b0, b, T.filter_ramp(ctx, reg.next, lids, b0, b, float(st.rng.uniform(0.25, 0.4)), 1.0)):
        devices.append("filter_open")
    every = T.drums_at(ctx, b0, b) + T.pitched_at(ctx, b0, b)
    if reg.add("crescendo", b0, b, T.crescendo(ctx, reg.next, every, b0, b, float(st.rng.uniform(0.72, 0.82)), float(st.rng.uniform(1.08, 1.18)))):
        devices.append("crescendo")
    if not devices:
        return run.skip(st, "no_carrier")
    run.note(st, ctx, b0, b, devices=devices, grown=st.data["grown"], release=ctx.section_of(b).kind)


# ── Catalogue ────────────────────────────────────────────────────────────────

register(Scn(
    "drumless_build", "build", ALL, "tension",
    practice="builds carried by pads, strings, keys or voices alone: a cappella / breakdown builds, the drumless "
             "pre-chorus of a ballad, club build-ups without a snare roll",
    how="club (and pop with a build-up section): no drum layer in the build-up section, no roll; filter opening and "
        "level rising on the pitched layers. Songs: drums and bass leave 4 or 8 bars before a chorus (`voice`: all but "
        "the voice and one harmony layer), then vocal line climbing, filter opening and crescendo on what is left",
    labels="`tension_device` strip (hold) + vocal_climb / filter_open / crescendo (ramps); club: section state "
           "`buildup`, flags `drumless`; layer_leave / layer_enter of the drums",
    plan=_drumless_plan, arrange=_drumless_arrange, apply=_drumless_apply))

register(Scn(
    "single_device_build", "build", SONG, "tension",
    practice="a chorus entry prepared by one thing only: just a riser, just a filter opening, just the band getting "
             "louder, just a snare build, just a stop",
    how="one device (param `device`: riser, filter_open, crescendo, snare_build, stop, vocal_climb; default random) "
        "over the last 2-8 bars before a chorus; the one-bar fill and the sweep that would lead in are removed",
    labels="one `tension_device` (+ its gradual events)",
    plan=lambda run, st, params, sections: own_entry(run, st, sections), prepare=_entry_prepare, apply=_single_apply,
    pairable=True))

register(Scn(
    "stacked_build", "build", SONG, "tension",
    practice="the big pre-chorus of a pop production: riser, filter opening, snare build, bass walk-up, climbing "
             "vocal and everybody getting louder at once",
    how="riser, filter_open, vocal_climb, snare_build, bass_climb and crescendo over the last 4 or 8 bars (whatever "
        "the line-up allows, at least three)",
    labels="3-6 overlapping `tension_device` events; `strength` of the occurrence = their noisy-or",
    plan=lambda run, st, params, sections: own_entry(run, st, sections, min_prev=5), prepare=_entry_prepare,
    apply=_stacked_apply, pairable=True))

register(Scn(
    "slow_build", "build", ALL, "tension",
    practice="long ramps: a filter opening over 16-32 bars into the first groove, a band that grows through a whole "
             "verse, layers that join one by one",
    how="low-pass opening on the harmony layers and velocities rising on every layer over 16 or 32 bars up to a "
        "section start; in 60 % up to three side layers enter a quarter of the span apart",
    labels="`tension_device` filter_open + crescendo with `bars` 16 / 32 (full length grading); layer_enter events",
    plan=_slow_plan, arrange=_slow_arrange, apply=_slow_apply))
