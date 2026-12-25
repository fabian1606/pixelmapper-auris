"""Tension devices of pop, hip-hop and band tracks: what arrangers, producers and bands do so
that the listener knows something is coming, and the exact labels of every such span.

Club tracks already carry tension material (build-up sections with rolls, risers and filters).
Songs build tension with other means, and without them a model trained on the generated set
cannot learn to raise its tension output on pop, band or hip-hop. This module writes those
devices into the finished parts of a track (after all generators, before the humaniser):

    plan(rng, params, sections)   before the time grid: decisions that bend the tempo (ritardando)
    apply(ctx, plan)              per section boundary one recipe (tension_recipes.py) built from
                                  the tools in tension_tools.py / tension_drums.py

Every device becomes one `tension_device` event (LABELS.md "Tension devices"):
    t .. t_end   start of the device and its **release point** (chorus downbeat, hook entry,
                 re-entry of the drums); `shape` "ramp" (tension rises to the release) or "hold"
                 (tension is there from the first moment: a stop, a stripped arrangement)
    strength     intended peak 0..1 = BASE[device] x length factor x small jitter (holds: also
                 x how much of the music stops)
    layers, has_fill, id (= `device_id` of the gradual events that belong to it)
Where the old label vocabulary can say it, the same device is also written as before (gradual
`velocity` / `roll` / `cutoff` / `gain_db` / `riser` / `sweep`, deviation `fill` / `roll`), so the
pattern model's present tension definition already sees those.

Random stream: its own generator (`[seed, 2]`), so the rest of a track's composition is the same
with and without devices (`compose(..., tension=False)` or PMGEN_TENSION=off for A/B sets).

Frequencies: how often a chorus follows a pre-chorus and how long pre-choruses are comes from the
Harmonix skeletons (forms/skeletons.json, 572 usable pop / hip-hop / band songs: pre-chorus before
29 % / 13 % / 17 % of the chorus entries; 4 or 8 bars in 72 % of them); fill lengths from the 647
4/4 fills of the Groove MIDI Dataset (1 bar 77 %, 2 bars 17 %, 3-4 bars 3 %, longer 1 %). All
recipe weights (how often a transition gets which device) are ESTIMATES from arranging practice:
no corpus on this machine annotates crescendos, stops, risers or filter moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.rand import chance, pick, tnormal
from gen.compose.templates import TrackParams

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

GENRES = ("pop", "hiphop", "band")
VERSION = 1
SHAPE_EXP = 1.5  # ramp exponent of the reference curve (same as pattern/tension.py)

# Intended peak tension of a device at full length (ramps: 16 bars, holds: one bar or more).
# Estimates, ordered by how strongly the device announces a release.
BASE = {
    "stop": 0.6, "tag_stop": 0.55, "crescendo": 0.55, "build_fill": 0.5, "snare_build": 0.5, "riser": 0.45,
    "ritardando": 0.45, "beat_cut": 0.45, "tacet": 0.4, "hat_roll": 0.4, "underwater": 0.4, "reverse": 0.35,
    "swell": 0.35, "strip": 0.35, "breakdown_chorus": 0.35, "cymbal_swell": 0.3, "filter_open": 0.3,
    "vocal_climb": 0.3, "bass_climb": 0.3, "thin": 0.25, "slide_808": 0.25, "halftime": 0.2,
    # Written by the scenario controls only (scenario.py): the tension that is left over from a
    # first build while a second one starts again from the bottom.
    "carry": 0.3,
}
HOLD = ("stop", "tag_stop", "beat_cut", "tacet", "strip", "breakdown_chorus", "thin", "halftime", "carry")


def length_factor(n_bars: float) -> float:
    """Grading of a ramp by its length (the formula of pattern/tension.py): 1 bar 0.4, 4 bars 0.7,
    16 bars 1.0."""
    return float(min(1.0, max(0.4, 0.4 + 0.15 * math.log2(max(n_bars, 1e-6)))))


def hold_factor(n_bars: float) -> float:
    """Grading of a hold: a one-beat hole is small, a whole silent bar is full."""
    return float(min(1.0, 0.55 + 0.45 * max(n_bars, 0.0)))


# ── Plan (before the time grid) ──────────────────────────────────────────────


@dataclass
class TensionPlan:
    """Early decisions + the random stream the recipes continue with."""

    rng: np.random.Generator
    holds: list[dict] = field(default_factory=list)  # ritardandi for timeline.human_tempo
    # Scenario controls (scenario.py; both empty / None by default): section starts whose recipe
    # is left to a scenario, and a wrapper `around(ctx, reg, boundary, call)` that runs the recipe
    # of a boundary (a paired variant undoes one of them).
    skip: set[int] = field(default_factory=set)
    around: Any = None


def last_chorus(sections: list[SectionPlan]) -> int | None:
    """Index of the last chorus-like section that follows a different kind of section."""
    idx = [i for i, s in enumerate(sections) if i > 0 and s.kind in ("chorus", "drop")
           and sections[i - 1].kind not in ("chorus", "drop")]
    return idx[-1] if len(idx) >= 2 else None


def plan(rng: np.random.Generator, params: TrackParams, sections: list[SectionPlan]) -> TensionPlan | None:
    """Plan of a track (None for club genres: their tension material is left as it is)."""
    if params.genre not in GENRES:
        return None
    tp = TensionPlan(rng=rng)
    li = last_chorus(sections)
    # Band: ritardando (sometimes with a held last beat) into the last chorus. Estimate: 7 % of
    # the songs; live tempo is the only tempo model that can bend (timeline.human_tempo).
    if params.feel == "band" and li is not None and sections[li - 1].n_bars >= 4 and chance(rng, 0.07):
        tp.holds.append({"bar": sections[li].start_bar, "bars": int(pick(rng, [1, 2], [0.6, 0.4])),
                         "depth": float(tnormal(rng, 0.13, 0.04, 0.06, 0.22)),
                         "fermata": float(pick(rng, [1.0, 1.5, 2.0], [0.5, 0.3, 0.2]))})
    return tp


# ── Registry ─────────────────────────────────────────────────────────────────


class Registry:
    """Collects the `tension_device` events of a track."""

    def __init__(self, ctx: "Ctx", rng: np.random.Generator):
        self.ctx, self.rng = ctx, rng
        self.devices: list[dict[str, Any]] = []
        self.halftime: set[int] = set()  # start bars of sections played in half-time
        self.count = 0  # devices registered so far (ids stay unique when a scenario removes one)

    @property
    def next(self) -> int:
        """Id the next registered device will get (tools write it into their gradual events)."""
        return self.count

    def add(self, device: str, b0: int, b1: int, layers: list[str], pos0: float = 0.0, has_fill: bool = False,
            scale: float = 1.0, **extra: Any) -> bool:
        """Register a device from position `pos0` of bar `b0` to its release on the bar line `b1`.
        Nothing is registered when no layer carries it (`layers` empty)."""
        ctx = self.ctx
        if not layers or b1 <= b0:
            return False
        shape = "hold" if device in HOLD else "ramp"
        bars = (b1 - b0) - pos0 / ctx.params.bar_beats
        f = hold_factor(bars) * self._share(b0, layers) if shape == "hold" else length_factor(bars)
        strength = float(np.clip(BASE[device] * f * scale * self.rng.uniform(0.85, 1.15), 0.05, 1.0))
        if b1 >= ctx.n_bars:
            release = "end"
        else:
            sec = ctx.section_of(b1)
            release = sec.kind if sec.start_bar == b1 else "reentry"
        ev = {"t": ctx.grid.t(b0, pos0), "type": "tension_device", "id": self.next, "device": device, "shape": shape,
              "t_end": ctx.grid.bar_start(b1), "bar": int(b0), "bar_end": int(b1), "bars": round(bars, 3),
              "strength": round(strength, 3), "release": release, "layers": sorted(set(layers)), "has_fill": bool(has_fill),
              **extra}
        self.devices.append(ev)
        self.count += 1
        ctx.events.append(ev)
        return True

    def remove(self, pred) -> int:
        """Take the devices for which `pred(event)` holds out of the labels again (scenario
        controls: their notes were overwritten). Returns how many."""
        gone = [d for d in self.devices if pred(d)]
        for d in gone:
            self.devices.remove(d)
            self.ctx.events.remove(d)
        return len(gone)


    def _share(self, bar: int, layers: list[str]) -> float:
        """Grading of a hold by how much of the music it takes away: 0.5 (one side layer of a
        full arrangement) .. 1.0 (everything that played in this or the previous bar). Kick,
        snare, bass and vocal count double."""
        ctx = self.ctx
        heavy = ("drums.kick", "drums.snare", "bass.main", "vocal.lead")
        around = {lid for lid, p in ctx.parts.items() if not lid.startswith("fx.") and p.role != "crash"
                  and (p.bars.get(bar) or p.bars.get(bar - 1))} | set(layers)
        w = lambda lids: sum(2.0 if l in heavy else 1.0 for l in lids)  # noqa: E731
        return 0.5 + 0.5 * w(set(layers)) / max(w(around), 1.0)


@dataclass
class Boundary:
    """A section start seen as a possible release point."""

    b: int  # first bar of the new section
    prev: SectionPlan
    nxt: SectionPlan
    unit: int  # bars per "felt" bar (2 in trap, which is counted at double time)
    main: bool  # entry of a chorus / hook / drop from another kind of section
    last: bool  # ... and it is the last such entry of the song
    stopped: bool = False  # the arrangement already stops here (band_dynamics / mutes)
    genre: str = "pop"


# ── Devices that the older code already writes ───────────────────────────────


def _label_existing(ctx: "Ctx", reg: Registry) -> set[int]:
    """Label what stagger.band_dynamics and variation.mutes did: stops before a chorus, a last
    chorus or a bridge that starts without drums, the beat dropping out at a phrase end. Returns
    the bars whose end is such a stop."""
    stopped: set[int] = set()
    groups: dict[tuple[int, int, str], list[str]] = {}
    for d in ctx.meta_info.get("band_dynamics", []):
        what = d["what"]
        if "stop before the chorus" in what:
            groups.setdefault((d["bars"][0], d["bars"][1], "stop"), []).append(d["layer"])
        elif what in ("last chorus starts stripped", "bridge starts without drums"):
            groups.setdefault((d["bars"][0], d["bars"][1], "tacet"), []).append(d["layer"])
    for (a, b, dev), layers in sorted(groups.items()):
        if dev == "stop":
            stopped.add(a)
            full = "drums.kick" in layers
            reg.add("stop", a, b, layers, scale=1.0 if full else 0.65, detail="full" if full else "drums_and_voice_go_on",
                    source="band_dynamics")
        else:
            reg.add("tacet", a, b, layers, scale=1.0 if b - a <= 4 else 0.75, source="band_dynamics")
    for m in ctx.meta_info.get("mutes", []):
        stopped.add(m["bar"])
        reg.add("beat_cut", m["bar"], m["bar"] + 1, m["layers"], pos0=m["pos"], source="mutes")
    return stopped


# ── Apply ────────────────────────────────────────────────────────────────────


def boundaries(ctx: "Ctx", stopped: set[int]) -> list[Boundary]:
    """All section starts after the first, with their role."""
    secs = ctx.sections
    unit = 2 if ctx.params.drum_style == "trap" else 1
    li = last_chorus(secs)
    out = []
    for i in range(1, len(secs)):
        prev, nxt = secs[i - 1], secs[i]
        main = nxt.kind in ("chorus", "drop") and prev.kind not in ("chorus", "drop")
        out.append(Boundary(b=nxt.start_bar, prev=prev, nxt=nxt, unit=unit, main=main, last=main and i == li,
                            stopped=(nxt.start_bar - 1) in stopped, genre=ctx.params.genre))
    return out


def apply(ctx: "Ctx", tp: TensionPlan) -> Registry:
    """Write and label the tension devices of a track (pop / hip-hop / band). Returns the
    registry (the scenario controls add their own devices to it and call `finalize` again)."""
    from gen.compose import tension_recipes as R  # late import: the recipes use this module

    rng = tp.rng
    reg = Registry(ctx, rng)
    stopped = _label_existing(ctx, reg)
    for h in tp.holds:  # the ritardando is in the grid already; here it gets its label
        lids = [lid for lid, p in ctx.parts.items() if any(p.bars.get(b) for b in range(h["bar"] - h["bars"], h["bar"]))]
        reg.add("ritardando", h["bar"] - h["bars"], h["bar"], lids, depth=round(h["depth"], 3), fermata=h["fermata"])
    R.sections_pass(ctx, rng, reg)
    lift_at = None
    for B in boundaries(ctx, stopped):
        if B.prev.state == "buildup":
            continue  # a build-up section with its roll / riser is already there (form.py, fx.py)
        if B.b in tp.skip:
            continue  # a scenario writes this transition itself (scenario.py)
        if tp.around is not None:
            tp.around(ctx, reg, B, lambda B=B: R.RECIPES[ctx.params.genre](ctx, rng, reg, B))
        else:
            R.RECIPES[ctx.params.genre](ctx, rng, reg, B)
        if B.last and B.nxt.n_bars >= 8 and chance(rng, R.KEY_LIFT_P[ctx.params.genre]):
            lift_at = B.b
    if lift_at is not None:
        from gen.compose.tension_tools import key_lift

        key_lift(ctx, lift_at, int(pick(rng, [2, 1], [0.6, 0.4])))
    finalize(ctx, reg)
    return reg


def finalize(ctx: "Ctx", reg: Registry) -> None:
    """Clean-up after all devices are written (again after the scenario controls added theirs)."""
    # A layer whose only notes were removed by a stop does not exist in the score: not a device layer.
    alive = {lid for lid, p in ctx.parts.items() if any(p.bars.values())}
    for d in reg.devices:
        d["layers"] = [l for l in d["layers"] if l in alive] or d["layers"]
    # Composer principles list bars in which their layers play: drop bars a strip removed.
    for pr in ctx.principles:
        pr["bars"] = [b for b in pr["bars"] if all(l not in ctx.parts or ctx.parts[l].on[b] for l in pr["layers"])]
    ctx.meta_info["tension"] = {"version": VERSION, "n_devices": len(reg.devices),
                                "devices": [d["device"] for d in reg.devices]}
