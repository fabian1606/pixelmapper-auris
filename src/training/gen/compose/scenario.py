"""Scenario controls: request tracks that contain given musical situations (README "Scenario
controls").

A *scenario* is a situation that is hard for a change / tension model: a build without drums, a
rise that is no build, a fake-out before a drop, a pattern switch in the hi-hat alone, 32 bars in
which nothing changes ... A *spec* asks for them with weights; the composer then biases or forces
one track accordingly, deterministically from the seed, and records what it wrote:

    compose("house", 7, scenario={"scenarios": {"fakeout_drop": 1.0, "decoy_filter": 0.5}})
    compose("pop", 7, scenario="spec.json")            # the same from a file (generate.py --scenario)
    compose("pop", 7, scenario=["hat_only_switch"])     # short form: every name with weight 1

Spec (JSON object, all keys optional):
    scenarios      {name: weight 0..1}   probability that a track gets the scenario (1 = always,
                                         0 = never); drawn independently per name from the seed
    by_genre       {genre: {name: weight}}  overrides of `scenarios` for one genre
    max_per_track  int (default 3)       at most this many scenarios in one track (weight-1 ones first)
    params         {name: {...}}         per-scenario settings (see the catalogue modules)
    pair           {"kind": ..., ...}    paired mode: two variants "a" / "b" of the same seed that
                                         differ in one span only (scenario_pairs.py)

Scenarios hook into the normal pipeline at up to five points, so they compose with real song
forms and the existing devices instead of bypassing them:
    plan      section list before the time grid (insert / resize / remove sections, flags)
    warp      beat times (tempo ramp, rubato)
    roster    which layers exist (acoustic line-ups)
    arrange   which layer plays in which bar, before the generators write notes
    apply     note edits after all generators and the tension devices, before the humaniser

Random streams: the choice of scenarios draws from `[seed, 3]`, each scenario from its own
`[seed, 3, crc32(name)]`; nothing here touches the main stream, and without a spec no code of
this module runs (`start` returns None): default tracks are bit-identical to before.

Record: `Score.meta["scenarios"]` = `{version, requested, chosen, applied, skipped}`; every written
occurrence is also a label event of type `scenario` (LABELS.md "Scenario events") and
`labels.track.scenarios` lists the names that are really in the track.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.scenario_tools import crc
from gen.compose.templates import TrackParams
from gen.compose.timeline import TimeGrid

if TYPE_CHECKING:
    from gen.compose.composer import Ctx
    from gen.compose.tension import Registry, TensionPlan

VERSION = 1
ALL = ("house", "techno", "dnb", "hiphop", "pop", "band")
CLUB = ("house", "techno", "dnb")
SONG = ("hiphop", "pop", "band")
FAMILIES = ("build", "decoy", "outcome", "swap", "acoustic", "switch", "deviation", "meter", "static")
SPEC_KEYS = ("scenarios", "by_genre", "max_per_track", "params", "pair", "genre", "note")
MAX_PER_TRACK = 3


# ── Catalogue ────────────────────────────────────────────────────────────────


@dataclass
class Scn:
    """One scenario of the catalogue: documentation plus its stage functions."""

    name: str
    family: str  # one of FAMILIES
    genres: tuple[str, ...]
    polarity: str  # "tension" (a build the model should rise on) | "not_tension" (looks like one, is none) | "neutral"
    practice: str  # the real musical practice it models
    how: str  # how it is realised in notes / automation
    labels: str  # which labels it produces
    needs: str = "nothing new"  # what the pattern targets must read in addition
    plan: Callable | None = None  # (run, st, params, sections)
    warp: Callable | None = None  # (run, st, grid, params, sections, tempo_events) -> grid
    roster: Callable | None = None  # (run, st, genre, roster) -> roster
    arrange: Callable | None = None  # (run, st, ctx)
    prepare: Callable | None = None  # (run, st, ctx, reg): before `apply`; in a pair done in both variants
    apply: Callable | None = None  # (run, st, ctx, reg)
    force_ts: tuple[int, int] | None = None  # the scenario is a time signature of the whole track
    pairable: bool = False  # the apply stage is the whole difference: usable as pair kind "scenario"
    excludes: tuple[str, ...] = ()  # scenarios that cannot share a track with this one


CATALOGUE: dict[str, Scn] = {}


def register(scn: Scn) -> Scn:
    """Add a scenario to the catalogue (called by the sc_*.py modules on import)."""
    assert scn.family in FAMILIES and scn.name not in CATALOGUE, scn.name
    CATALOGUE[scn.name] = scn
    return scn


@dataclass
class St:
    """State of one chosen scenario through the stages of a run."""

    name: str
    rng: np.random.Generator
    params: dict[str, Any]
    data: dict[str, Any] = field(default_factory=dict)
    active: bool = True


# ── Spec ─────────────────────────────────────────────────────────────────────


def load_spec(spec: Any) -> dict[str, Any] | None:
    """Normalise a spec (dict, path of a JSON file, list of names, None) and check its names."""
    if spec is None:
        return None
    if isinstance(spec, (str, os.PathLike)):
        with open(spec) as fh:
            spec = json.load(fh)
    if isinstance(spec, (list, tuple)):
        spec = {"scenarios": {str(n): 1.0 for n in spec}}
    if not isinstance(spec, dict):
        raise TypeError(f"scenario spec must be a dict, a path or a list of names, not {type(spec).__name__}")
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    if unknown:
        raise ValueError(f"unknown spec keys {unknown} (expected some of {SPEC_KEYS})")
    tables = [spec.get("scenarios", {})] + list(spec.get("by_genre", {}).values()) + [spec.get("params", {})]
    bad = sorted({n for t in tables for n in t} - set(CATALOGUE))
    if bad:
        raise ValueError(f"unknown scenarios {bad}; known: {sorted(CATALOGUE)}")
    bad = sorted(set(spec.get("by_genre", {})) - set(ALL))
    if bad:
        raise ValueError(f"unknown genres in by_genre: {bad}")
    if spec.get("pair") is not None:
        from gen.compose.scenario_pairs import check_pair_spec

        check_pair_spec(spec["pair"])
    return spec


def weights_for(spec: dict[str, Any], genre: str) -> dict[str, float]:
    """Scenario weights of a spec for one genre (0..1)."""
    w = dict(spec.get("scenarios", {}))
    w.update(spec.get("by_genre", {}).get(genre, {}))
    return {n: float(min(1.0, max(0.0, x))) for n, x in w.items()}


def start(spec: Any, genre: str, seed: int, variant: str | None = None) -> "Run | None":
    """The scenario run of one track, or None without a spec (default behaviour)."""
    spec = load_spec(spec)
    return None if spec is None else Run(spec, genre, int(seed), variant)


# ── Run ──────────────────────────────────────────────────────────────────────


class Run:
    """Scenario controls of one composition: which scenarios, their stages, the record."""

    def __init__(self, spec: dict[str, Any], genre: str, seed: int, variant: str | None):
        from gen.compose.scenario_pairs import Pair

        self.spec, self.genre, self.seed = spec, genre, seed
        self.weights = weights_for(spec, genre)
        self.applied: list[dict[str, Any]] = []  # occurrences really written
        self.skipped: list[dict[str, str]] = []  # chosen but not written, with the reason
        self.claims: list[tuple[int, int]] = []  # bar spans a scenario already uses
        self.owned: list[SectionPlan] = []  # sections whose entry a scenario writes itself (no recipe)
        self.changed_form: list[str] = []  # scenarios that edited the section list
        self.pair = Pair(spec["pair"], genre, seed, variant or "a") if spec.get("pair") else None
        self.stable = self.pair is not None  # paired variants: order-independent realisation (composer.py)
        names = self._choose(np.random.default_rng([seed, 3]))
        if self.pair and self.pair.scenario:
            if genre not in CATALOGUE[self.pair.scenario].genres:  # the pair cannot be made in this genre: two equal tracks
                self.pair.note, self.pair.scenario = f"{self.pair.scenario} is not written in {genre} tracks", None
                self.pair.kind_off = True
            elif self.pair.scenario not in names:
                names.append(self.pair.scenario)
        params = spec.get("params", {})
        self.states = {n: St(n, np.random.default_rng([seed, 3, crc(n)]), dict(params.get(n, {})))
                       for n in CATALOGUE if n in names}
        if self.pair and self.pair.scenario:
            self.states[self.pair.scenario].params.update(self.pair.spec.get("params", {}))
        self.chosen = list(self.states)
        self.force_ts = next((CATALOGUE[n].force_ts for n in self.chosen if CATALOGUE[n].force_ts), None)

    def _choose(self, rng: np.random.Generator) -> list[str]:
        """Scenarios of this track: one independent draw per requested name (catalogue order),
        then the genre filter, exclusions and the cap."""
        drawn = [n for n in CATALOGUE if n in self.weights and rng.random() < self.weights[n]]
        keep: list[str] = []
        for n in drawn:
            scn = CATALOGUE[n]
            if self.genre not in scn.genres:
                self.skipped.append({"name": n, "reason": "genre"})
            elif any(n in CATALOGUE[k].excludes or k in scn.excludes for k in keep):
                self.skipped.append({"name": n, "reason": "excluded"})
            else:
                keep.append(n)
        cap = int(self.spec.get("max_per_track", MAX_PER_TRACK))
        if len(keep) > cap:
            sure = [n for n in keep if self.weights[n] >= 1.0]
            rest = [n for n in keep if self.weights[n] < 1.0]
            rest = [rest[i] for i in sorted(rng.permutation(len(rest))[:max(0, cap - len(sure))])]
            for n in keep:
                if n not in sure[:cap] + rest:
                    self.skipped.append({"name": n, "reason": "max_per_track"})
            keep = [n for n in keep if n in sure[:cap] + rest]
        return keep

    # ── Services for the scenario functions ──
    def skip(self, st: St, reason: str) -> None:
        """The scenario cannot be written in this track (recorded with the reason)."""
        if st.active:
            st.active = False
            self.skipped.append({"name": st.name, "reason": reason})

    def free(self, b0: int, b1: int) -> bool:
        """True when no scenario uses a bar of [b0, b1) yet."""
        return all(b1 <= a or b0 >= b for a, b in self.claims)

    def claim(self, b0: int, b1: int) -> None:
        """Reserve bars [b0, b1) for the calling scenario."""
        self.claims.append((int(b0), int(b1)))

    def own(self, sec: SectionPlan) -> None:
        """The entry of `sec` belongs to a scenario: the tension recipes leave it alone."""
        self.owned.append(sec)

    def note(self, st: St, ctx: "Ctx", b0: int, b1: int, pos0: float = 0.0, touch: tuple[int, int] | None = None,
             **info: Any) -> dict[str, Any]:
        """Record one written occurrence: bars [b0, b1) (from position `pos0` of b0), plus the
        scenario's own numbers. `touch` = all bars the edit changed when that is more than the
        occurrence (a paired variant differs in exactly these bars). Also a label event."""
        scn = CATALOGUE[st.name]
        occ = {"name": st.name, "family": scn.family, "polarity": info.pop("polarity", scn.polarity),
               "bar": int(b0), "bar_end": int(b1), "bars": round(b1 - b0 - pos0 / ctx.params.bar_beats, 3),
               "t": float(ctx.grid.t(b0, pos0)), "t_end": float(ctx.grid.bar_start(b1)), **info}
        self.applied.append(occ)
        ctx.events.append({"type": "scenario", **occ})
        self.claim(*(touch or (b0, b1)))
        occ["_touch"] = tuple(touch or (b0, b1))
        return occ

    # ── Stages (called by composer.compose in this order) ──
    def _each(self, stage: str):
        """(scenario, state) of every still active scenario that has the stage."""
        for name, st in self.states.items():
            fn = getattr(CATALOGUE[name], stage)
            if fn is not None and st.active:
                yield fn, st

    def plan(self, params: TrackParams, sections: list[SectionPlan]) -> None:
        """Section list edits."""
        before = [(s.name, s.n_bars) for s in sections]
        for fn, st in self._each("plan"):
            fn(self, st, params, sections)
            now = [(s.name, s.n_bars) for s in sections]
            if now != before:
                self.changed_form.append(st.name)
                before = now

    def tension_plan(self, tp: "TensionPlan", sections: list[SectionPlan]) -> None:
        """Tell the tension recipes which transitions scenarios write themselves; hook a paired
        variant of kind "transition" into them."""
        tp.skip = {s.start_bar for s in self.owned}
        if self.pair is not None:
            self.pair.hook_tension(self, tp)

    def warp(self, grid: TimeGrid, params: TrackParams, sections: list[SectionPlan], tempo_events: list[dict]) -> TimeGrid:
        """Tempo edits."""
        for fn, st in self._each("warp"):
            grid = fn(self, st, grid, params, sections, tempo_events)
        return grid

    def roster(self, genre: str, roster: list) -> list:
        """Line-up edits."""
        for fn, st in self._each("roster"):
            roster = fn(self, st, genre, roster)
        return roster

    def arrange(self, ctx: "Ctx") -> None:
        """Arrangement edits."""
        for fn, st in self._each("arrange"):
            fn(self, st, ctx)

    def apply(self, ctx: "Ctx", reg: "Registry") -> None:
        """Note edits; the paired edit comes last, so nothing that follows depends on it."""
        last = self.pair.scenario if self.pair else None
        for fn, st in self._each("apply"):
            if st.name != last:
                self.prepare(st, ctx, reg)
                if st.active:
                    fn(self, st, ctx, reg)
        if self.pair is not None:
            self.pair.apply(self, ctx, reg)

    def prepare(self, st: St, ctx: "Ctx", reg: "Registry") -> None:
        """Run the scenario's `prepare` stage (choices and clean-up before its edit)."""
        fn = CATALOGUE[st.name].prepare
        if fn is not None and st.active:
            fn(self, st, ctx, reg)

    def record(self, grid: TimeGrid) -> dict[str, Any]:
        """Entries for `Score.meta` (`scenarios`, and `pair` in paired mode)."""
        for occ in self.applied:
            occ.pop("_touch", None)
        out: dict[str, Any] = {"scenarios": {
            "version": VERSION, "requested": self.weights, "chosen": self.chosen,
            "applied": self.applied, "skipped": self.skipped, "changed_form": self.changed_form}}
        if self.pair is not None:
            out["pair"] = self.pair.record()
        return out


# The catalogue modules register their scenarios on import (they import `register` from here).
from gen.compose import sc_build, sc_decoy, sc_outcome, sc_arrange, sc_pattern, sc_time  # noqa: E402,F401
