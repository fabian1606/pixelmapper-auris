"""Paired mode of the scenario controls: minimal pairs.

Two variants "a" and "b" of the same genre and seed that share form, tempo, key, roster, presets
and every note and automation point outside one span, and differ inside it in ONE thing:

    spec["pair"] = {"kind": ..., ...}        compose(genre, seed, scenario=spec, variant="a" | "b")

    kind          a                                   b
    scenario      with the scenario `name`             without it (any catalogue entry marked pairable:
                                                       a pattern switch, a decoy, a pause, a fake-out ...)
    device        with one tension device              without it. Songs: `device` = riser, filter_open,
                                                       crescendo, snare_build, stop, vocal_climb before a
                                                       chorus. Club: `device` = roll, riser, sweep, hpf or
                                                       build (all of them) of one build-up section
    transition    with everything the tension recipe   without (pop / hip-hop / band): the per-transition
                  wrote at one chorus entry            form of PMGEN_TENSION=off
    join          a layer joins at a bar               it does not (it stays out for its run, at most 16 bars)
    leave         a layer drops out at a bar           it plays on
    decoy         a build that is released into the    the same rise, no release: the bars after it repeat
                  next section                         the groove from before the rise
    salience      a big change (switch: hat + kick +   the same change, small (switch: the hi-hat alone;
                  bass; join: all entering layers)     join: one layer)

How the variants stay equal: both run exactly the same code, including the edit that makes the
difference; the variant that should not have it restores a snapshot taken just before
(scenario_tools.snapshot). Random generators are not restored, so every later draw is the same.
The paired edit is the last edit of the track, and the realisation is "stable" (composer.py,
humanize.py): micro-timing and velocity of a bar, and preset, level and pan of a layer, come from
generators keyed by (seed, layer, bar), not from one running stream.

Record: `Score.meta["pair"]` / `labels.track.pair` = `{id, variant, kind, what: {a, b}, span:
{bar0, bar1, t0, t1}, target, empty}`. `empty` = no place for the edit was found: both variants
are the same track. `pair_check.py` diffs two variants and confirms nothing else changed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from gen.compose.harmony import ChordSpan
from gen.compose.sc_build import device_free, main_entries
from gen.compose.sc_pattern import bass_grid, established, hat_grid, shift_kicks, switch_layer, switch_points
from gen.compose.scenario_tools import (CORE, clear_oneshots, drop_ramps, restore, snapshot, sounding, undeviate)

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.scenario import Run
    from gen.compose.tension import Registry, TensionPlan

KINDS = ("scenario", "device", "transition", "join", "leave", "decoy", "salience")
CLUB_DEVICES = ("build", "roll", "riser", "sweep", "hpf")
SONG_DEVICES = ("riser", "filter_open", "crescendo", "snare_build", "stop", "vocal_climb")
SONG = ("hiphop", "pop", "band")
# The variant in which the edit is undone: additive edits make "a", subtractive ones make "b".
UNDO_IN = {"scenario": "b", "transition": "b", "salience": "b", "leave": "b", "device": "a", "join": "a", "decoy": "a"}
MAX_SPAN = 16  # a layer stays out / in for at most this many bars


def check_pair_spec(pair: dict[str, Any]) -> None:
    """Raise on an unusable pair spec."""
    from gen.compose.scenario import CATALOGUE

    kind = pair.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown pair kind {kind!r} (expected one of {KINDS})")
    if kind == "scenario":
        name = pair.get("name")
        if name not in CATALOGUE or not CATALOGUE[name].pairable:
            raise ValueError(f"pair kind 'scenario' needs a pairable scenario name, one of "
                             f"{sorted(n for n, s in CATALOGUE.items() if s.pairable)}")


class Pair:
    """The paired edit of one track and its record."""

    def __init__(self, spec: dict[str, Any], genre: str, seed: int, variant: str):
        if variant not in ("a", "b"):
            raise ValueError(f"variant must be 'a' or 'b', not {variant!r}")
        self.spec, self.kind, self.genre, self.seed, self.variant = spec, spec["kind"], genre, seed, variant
        self.rng = np.random.default_rng([seed, 4])
        self.kind_off = False  # True: this pair cannot be made in this genre (both variants are the same track)
        self.span: tuple[int, int, float, float] | None = None
        self.what: dict[str, str] = {}
        self.target: dict[str, Any] = {}
        self.note = ""
        # Kinds that are a catalogue scenario written with and without.
        self.scenario = spec["name"] if self.kind == "scenario" else \
            "single_device_build" if self.kind == "device" and genre in SONG else None
        if self.kind == "device" and genre in SONG and spec.get("device"):
            if spec["device"] not in SONG_DEVICES:  # (a club device in a batch that also has songs: no pair here)
                self.note, self.scenario, self.kind_off = f"device {spec['device']} is a club build-up device", None, True
            self.spec = {**spec, "params": {**spec.get("params", {}), "device": spec["device"]}}
        self._start = int(self.rng.integers(0, 2))  # transition: first chorus entry considered

    @property
    def undo(self) -> bool:
        """True when this variant restores the state from before the edit."""
        if self.scenario is not None:
            return self.variant == "b"  # (a scenario is written: undone in the variant without it)
        if self.kind == "salience" and self.spec.get("change") == "join":
            return self.variant == "a"  # (the edit takes layers out: it makes the small variant)
        return self.variant == UNDO_IN[self.kind]

    def _set(self, ctx: "Ctx", b0: int, b1: int, a: str, b: str, **target: Any) -> None:
        """Record the differing span (bars [b0, b1)) and what the variants are."""
        self.span = (int(b0), int(b1), float(ctx.grid.bar_start(b0)), float(ctx.grid.bar_start(b1)))
        self.what = {"a": a, "b": b}
        self.target = target

    # ── Kind "transition": inside the tension recipes ──
    def hook_tension(self, run: "Run", tp: "TensionPlan") -> None:
        """Wrap the recipe calls: the first chorus entry (from a random start) whose recipe
        writes a device is the paired one."""
        if self.kind != "transition":
            return
        seen = [0]

        def around(ctx: "Ctx", reg: "Registry", B, call) -> None:
            if self.span is not None or not B.main:
                return call()
            seen[0] += 1
            if seen[0] <= self._start:
                return call()
            snap = snapshot(ctx, reg)
            n0 = len(reg.devices)
            call()
            new = reg.devices[n0:]
            if not new:
                return
            b0 = min(d["bar"] for d in new)
            b1 = min(ctx.n_bars, max([B.b] + [d["bar_end"] for d in new]) + 1)  # (+1: the crash on the release bar)
            self._set(ctx, b0, b1, "with the tension devices of this chorus entry: " + ", ".join(d["device"] for d in new),
                      "without them", release_bar=int(B.b), devices=[d["device"] for d in new])
            if self.undo:
                restore(ctx, snap, reg)

        tp.around = around

    # ── All other kinds: the last edit of the apply stage ──
    def apply(self, run: "Run", ctx: "Ctx", reg: "Registry") -> None:
        """Make the paired edit (and undo it in the variant that should not have it)."""
        from gen.compose.scenario import CATALOGUE

        if self.kind_off:
            return  # (the pair's scenario does not exist in this genre)
        if self.kind == "transition":
            if self.span is None:
                self.note = "no chorus entry got a tension device"
            return
        if self.scenario is not None:
            st = run.states[self.scenario]
            if st.active:
                run.prepare(st, ctx, reg)
            snap = snapshot(ctx, reg)
            n0 = len(run.applied)
            if st.active:
                CATALOGUE[self.scenario].apply(run, st, ctx, reg)
            occs = run.applied[n0:]
            if not occs:
                self.note = "scenario not written: " + next((s["reason"] for s in run.skipped if s["name"] == self.scenario), "?")
                return
            b0, b1 = min(o["_touch"][0] for o in occs), max(o["_touch"][1] for o in occs)
            info = {k: v for k, v in occs[0].items() if k not in ("_touch", "t", "t_end", "name", "family")}
            self._set(ctx, b0, b1, f"with {self.scenario}", f"without {self.scenario}", scenario=self.scenario, **info)
            if self.undo:
                restore(ctx, snap, reg)
                del run.applied[n0:]
            return
        common, edit = EDITS[self.kind]
        state = common(self, ctx, reg) if common else None
        if common and state is None:
            return
        snap = snapshot(ctx, reg)
        edit(self, ctx, reg, state)
        if self.span is not None and self.undo:
            restore(ctx, snap, reg)

    def record(self) -> dict[str, Any]:
        """Entry for `Score.meta["pair"]`."""
        span = None if self.span is None else dict(zip(("bar0", "bar1", "t0", "t1"), self.span))
        return {"id": f"{self.genre}_{self.seed:09d}_{self.kind}", "variant": self.variant, "kind": self.kind,
                "what": self.what, "span": span, "target": self.target, "empty": span is None, "note": self.note}


# ── Shared ───────────────────────────────────────────────────────────────────


def _runs(ctx: "Ctx") -> list[tuple[str, int, int]]:
    """(layer, first bar, end bar) of every stretch in which a layer is arranged without a break."""
    out = []
    for lid, p in ctx.parts.items():
        if p.oneshot or lid.startswith("fx."):
            continue
        s = None
        for bar in range(ctx.n_bars + 1):
            on = bar < ctx.n_bars and p.on[bar]
            if on and s is None:
                s = bar
            if not on and s is not None:
                out.append((lid, s, bar))
                s = None
    return out


def _unit(ctx: "Ctx", lid: str, s: int, e: int) -> list[str]:
    """The layers that move with `lid`: a live kit enters and leaves as a whole."""
    live = ctx.params.live_drums or ctx.params.genre == "band"
    if not (live and lid.startswith("drums.")):
        return [lid]
    return [l for l, p in ctx.parts.items() if l.startswith("drums.") and not p.oneshot and any(p.on[s:e])]


def _take_out(ctx: "Ctx", reg: "Registry", lids: list[str], b0: int, b1: int) -> None:
    """The layers do not play in bars [b0, b1): notes, arrangement, their ramps and effects of
    theirs that start there are removed; notes ringing in are cut at b0."""
    from gen.compose.tension_tools import _trim

    t0, t1 = ctx.grid.bar_start(b0), ctx.grid.bar_start(b1)
    for lid in lids:
        p = ctx.parts[lid]
        for bar in range(b0, b1):
            p.clear(bar)
            ctx.on[lid][bar] = False
        _trim(ctx, p, b0, 0.0)
    # (ramps that run across the span's edges stay: the layer still plays under them outside)
    drop_ramps(ctx, lambda lid, prm, a, b: lid in lids and a >= t0 - 1e-6 and b <= t1 + 1e-6)


def _quiet(ctx: "Ctx", reg: "Registry", run_free, b0: int, b1: int) -> bool:
    """True when nothing else special happens in bars [b0, b1) (no device, no scenario)."""
    return device_free(reg, b0, b1) and run_free(b0, b1)


# ── join / leave ─────────────────────────────────────────────────────────────


def _join(pair: Pair, ctx: "Ctx", reg: "Registry", _state) -> None:
    """Variant b: a layer that enters at a bar stays out (for its run, at most 16 bars)."""
    want = pair.spec.get("layer")
    cands = [(l, s, e) for l, s, e in _runs(ctx) if s > 0 and e - s >= 4 and (want is None or l == want)
             and sounding(ctx, s - 1, s) and device_free(reg, s - 1, s + 1) and ctx.parts[l].bars.get(s)
             and len(sounding(ctx, s, s + 1)) > len(_unit(ctx, l, s, e))]
    if not cands:
        pair.note = "no layer entry found"
        return
    lid, s, e = cands[int(pair.rng.integers(len(cands)))]
    e = e if e - s <= 2 * MAX_SPAN else s + MAX_SPAN
    lids = _unit(ctx, lid, s, e)
    _take_out(ctx, reg, lids, s, e)
    pair._set(ctx, s, e, f"{', '.join(lids)} join at bar {s}", f"they stay out until bar {e}", layers=lids, event_bar=s, event="enter")


def _leave(pair: Pair, ctx: "Ctx", reg: "Registry", _state) -> None:
    """Variant a: a layer drops out in the middle of its run (for the rest of it, at most 16 bars)."""
    want = pair.spec.get("layer")
    cands = []
    for l, s, e in _runs(ctx):
        m = s + max(4, ((e - s) // 2) // 4 * 4)
        if e - s >= 8 and m < e - 1 and (want is None or l == want) and device_free(reg, m - 1, m + 1) \
                and len(sounding(ctx, m, m + 1)) > len(_unit(ctx, l, m, e)):
            cands.append((l, m, min(e, m + MAX_SPAN)))
    if not cands:
        pair.note = "no layer run of 8 bars found"
        return
    lid, m, e = cands[int(pair.rng.integers(len(cands)))]
    lids = _unit(ctx, lid, m, e)
    _take_out(ctx, reg, lids, m, e)
    pair._set(ctx, m, e, f"{', '.join(lids)} drop out at bar {m} (back at bar {e})", "they play on", layers=lids, event_bar=m,
              event="leave")


# ── device (club build-ups) ──────────────────────────────────────────────────


def _club_device(pair: Pair, ctx: "Ctx", reg: "Registry", _state) -> None:
    """Variant b: one build-up section loses its roll, riser, sweep, high-pass ramps, or all."""
    want = pair.spec.get("device") or "build"
    if want not in CLUB_DEVICES:  # (a song device in a batch that also has club tracks: no pair here)
        pair.note = f"device {want} is not a club build-up device {CLUB_DEVICES}"
        return
    g = ctx.grid
    secs = [s for s in ctx.sections if s.state == "buildup"]
    for i in pair.rng.permutation(len(secs)):
        sec = secs[int(i)]
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        t0, t1 = g.bar_start(a), g.bar_start(b)
        inside = lambda x0, x1: x0 >= t0 - 1e-6 and x1 <= t1 + 1e-3  # noqa: E731
        roll = [l for l, p in ctx.parts.items() if any(str(p.rhythm[x] or "").startswith("buildroll") for x in range(a, b))]
        has = {"roll": bool(roll),
               "riser": any(x in ctx.parts["fx.riser"].bars for x in range(a, b)) if "fx.riser" in ctx.parts else False,
               "sweep": any(x in ctx.parts["fx.sweep"].bars for x in range(a, b)) if "fx.sweep" in ctx.parts else False,
               "hpf": any(prm == "hpf" and any(inside(r[0], r[1]) for r in ramps) for (_, prm), ramps in ctx._ramps.items())}
        todo = [d for d in (CLUB_DEVICES[1:] if want == "build" else (want,)) if has[d]]
        if not todo:
            continue
        if "roll" in todo:
            for lid in roll:
                for x in range(a, b):
                    ctx.parts[lid].clear(x)
                    ctx.on[lid][x] = False
            drop_ramps(ctx, lambda lid, prm, x0, x1: lid in roll and prm in ("roll", "velocity") and inside(x0, x1))
            if "drums.kick" in ctx.parts:  # (the roll code may have thinned the kick of the last bar)
                undeviate(ctx.parts["drums.kick"], b - 1)
        for d in ("riser", "sweep"):
            if d in todo:
                clear_oneshots(ctx, a, b, lids=(f"fx.{d}",))
        if "hpf" in todo:
            drop_ramps(ctx, lambda lid, prm, x0, x1: prm == "hpf" and inside(x0, x1))
        if want == "build":  # nothing builds any more: the section is no build-up in the labels
            sec.state = "groove"
            sec.flags.discard("build_roll")
        pair._set(ctx, a, b, "build-up with " + ", ".join(todo), "the same section without " + ", ".join(todo),
                  devices=todo, section=sec.name, release_bar=b)
        return
    pair.note = f"no build-up section with {want}"


# ── decoy: the same rise, no release ─────────────────────────────────────────


def _copy_chords(ctx: "Ctx", src: int, dst: int, k: int) -> None:
    """The chords of bars [dst, dst + k) become those of bars [src, src + k)."""
    bpb = ctx.params.bpb
    s0, s1, d0, d1 = src * bpb, (src + k) * bpb, dst * bpb, (dst + k) * bpb
    out, copies = [], []
    for sp in ctx.chords.spans:
        end = sp.beat + sp.beats
        if sp.beat < s1 - 1e-9 and end > s0 + 1e-9:  # overlaps the source: a shifted, clipped copy
            a, b = max(sp.beat, s0), min(end, s1)
            copies.append(ChordSpan(a + d0 - s0, b - a, sp.root, sp.quality, sp.numeral, sp.push if a == sp.beat else 0.0))
        if end <= d0 + 1e-9 or sp.beat >= d1 - 1e-9:
            out.append(sp)
            continue
        if sp.beat < d0 - 1e-9:
            out.append(ChordSpan(sp.beat, d0 - sp.beat, sp.root, sp.quality, sp.numeral, sp.push))
        if end > d1 + 1e-9:
            out.append(ChordSpan(float(d1), end - d1, sp.root, sp.quality, sp.numeral, 0.0))
    ctx.chords.spans[:] = sorted(out + copies, key=lambda sp: sp.beat)


def _decoy(pair: Pair, ctx: "Ctx", reg: "Registry", _state) -> None:
    """Variant b: after a build the next section does not start; for 4 or 8 bars the groove from
    before the rise plays again (the section's own bars follow after that, unannounced)."""
    cands = []
    for i in main_entries(ctx.sections):
        nxt, prev = ctx.sections[i], ctx.sections[i - 1]
        b = nxt.start_bar
        ramps = [d["bar"] for d in reg.devices if d["bar_end"] == b and d["shape"] == "ramp"]
        rise = prev.start_bar if prev.state == "buildup" else min(ramps) if ramps else None
        if rise is None or any(d["bar"] < b < d["bar_end"] or d["bar"] >= b and d["bar"] < b + 8 for d in reg.devices):
            continue
        for k in (8, 4):
            if rise - k >= 0 and nxt.n_bars >= k + 4 and sounding(ctx, rise - k, rise) and "sc" not in nxt.flags:
                cands.append((nxt, b, rise, k))
                break
    if not cands:
        pair.note = "no released build found"
        return
    nxt, b, rise, k = cands[int(pair.rng.integers(len(cands)))]
    src = rise - k
    for lid, p in ctx.parts.items():
        for j in range(k):
            x, y = b + j, src + j
            if y in p.bars:
                p.bars[x] = list(p.bars[y])
            else:
                p.bars.pop(x, None)
            p.on[x], p.rhythm[x], p.pitch[x], p.period[x], p.dev[x] = p.on[y], p.rhythm[y], p.pitch[y], p.period[y], list(p.dev[y])
            if lid in ctx.on:
                ctx.on[lid][x] = ctx.on[lid][y]
    # (automation of the section is left as it is: the repeated bars play under it)
    _copy_chords(ctx, src, b, k)
    for d in reg.devices:  # the build is not released: the devices end, nothing answers them
        if d["bar_end"] == b:
            d["release"] = "none"
    nxt.drop, nxt.state = False, "groove" if nxt.state == "drop" else nxt.state
    nxt.flags.add("late_entry")
    pair._set(ctx, b, b + k, f"the build from bar {rise} is released into the {nxt.name} at bar {b}",
              f"the same build, then bars {src}-{src + k - 1} again; the {nxt.name} follows at bar {b + k} without a build",
              rise_bar=rise, release_bar=b, source_bar=src)


# ── salience: the same change, big or small ──────────────────────────────────


def _sal_common(pair: Pair, ctx: "Ctx", reg: "Registry"):
    """Both variants: the small change. Switch: the hi-hat changes its pattern at a phrase start
    where kick or bass could change too. Join: nothing (the big entry is already there)."""
    change = pair.spec.get("change", "switch")
    if change == "join":
        return {"change": "join"}
    if change != "switch":
        raise ValueError("pair kind 'salience': change must be 'switch' or 'join'")
    hats = [l for l in ("drums.hat_closed", "drums.ride", "drums.shaker", "drums.hat_open") if l in ctx.parts]
    big = lambda s: [l for l in ("drums.kick", "bass.main") if established(ctx, l, s)  # noqa: E731
                     and (l != "drums.kick" or any(e.pos > 1e-9 for e in ctx.parts[l].bars[s]))]
    pts = [(s, e, h) for h in hats for s, e in switch_points(type("R", (), {"free": staticmethod(lambda a, b: True)}), ctx, reg,
                                                             lambda s, h=h: established(ctx, h, s) and bool(big(s)))]
    if not pts:
        pair.note = "no phrase start where hat and kick / bass run established patterns"
        return None
    s, e, hat = pts[int(pair.rng.integers(len(pts)))]
    p = ctx.parts[hat]
    fn, tag = hat_grid(ctx, p.role, len({ev.pos for ev in p.bars[s - 1]}) > 2 * ctx.params.bpb)
    more = big(s)
    switch_layer(ctx, hat, s, e, fn, tag, True, False)
    return {"change": "switch", "s": s, "e": e, "hat": hat, "more": more}


def _sal_edit(pair: Pair, ctx: "Ctx", reg: "Registry", state) -> None:
    """Variant a (switch): kick and bass switch too. Variant b (join): all but one of the layers
    that enter together stay out."""
    if state["change"] == "switch":
        s, e = state["s"], state["e"]
        for lid in state["more"]:
            if lid == "drums.kick":
                switch_layer(ctx, lid, s, e, shift_kicks(ctx), "~sh", True, False)
            else:
                fn, tag = bass_grid(ctx, len({ev.pos for ev in ctx.parts[lid].bars[s - 1]}) >= 2 * ctx.params.bpb)
                switch_layer(ctx, lid, s, e, fn, tag, True, True)
        pair._set(ctx, s, e, f"pattern switch at bar {s} in {state['hat']} and {', '.join(state['more'])}",
                  f"pattern switch at bar {s} in {state['hat']} alone", event_bar=s, event="switch", small=[state["hat"]],
                  big=[state["hat"]] + state["more"])
        return
    starts: dict[int, list[tuple[str, int]]] = {}
    for l, s, e in _runs(ctx):
        if s > 0 and e - s >= 4 and ctx.parts[l].bars.get(s):
            starts.setdefault(s, []).append((l, e))
    groups = lambda v: len({l.split(".")[0] if l.startswith("drums.") else l for l, _ in v})  # noqa: E731
    cands = [(s, v) for s, v in starts.items() if groups(v) >= 2 and device_free(reg, s - 1, s + 1)]
    cands = [c for c in cands if groups(c[1]) >= 3] or cands  # (three or more entering layers where a track has them)
    if not cands:
        pair.note = "no bar where several layers enter together"
        return
    s, group = cands[int(pair.rng.integers(len(cands)))]
    side = [l for l, _ in group if l not in CORE and not l.startswith("drums.")] or [group[0][0]]
    keep = side[int(pair.rng.integers(len(side)))]
    e = min(min(e for _, e in group), s + MAX_SPAN)
    gone = [l for l, _ in group if l != keep]
    _take_out(ctx, reg, gone, s, e)
    pair._set(ctx, s, e, f"{len(group)} layers join at bar {s}: {', '.join(l for l, _ in group)}", f"only {keep} joins there",
              event_bar=s, event="enter", small=[keep], big=[l for l, _ in group])


EDITS = {"join": (None, _join), "leave": (None, _leave), "device": (None, _club_device), "decoy": (None, _decoy),
         "salience": (_sal_common, _sal_edit)}
