"""`compose(genre, seed) -> Score`: the orchestration of one track.

Order: template parameters -> form -> time grid (tempo curve) -> chords ->
arrangement (which layer plays where) -> drums -> bass -> harmony layers ->
melodic layers -> fx / automation -> realisation (micro-timing, velocities)
-> Score with label bookkeeping in `Score.meta` and `Score.events`.

Determinism: one `np.random.Generator` seeded with the track seed drives all
composition decisions in a fixed order; instrument presets get their own
generator (`[seed, 1]`) so changes in the preset code never change the
composition of a seed.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

import numpy as np

from gen.compose.arrange import arrange
from gen.compose.band import arrange_band, band_roster, compose_band
from gen.compose.bass import compose_bass
from gen.compose.drums import compose_drums
from gen.compose import skeleton
from gen.compose.form import SectionPlan, finish, plan_form
from gen.compose.fx import compose_fx
from gen.compose.harmony import ChordTrack, build_chords
from gen.compose.humanize import Humanizer
from gen.compose.keys import compose_keys
from gen.compose.melody import compose_melody, double_of
from gen.compose.part import Part
from gen.compose.rand import chance, tnormal
from gen.compose import scenario as scenario_controls
from gen.compose.scenario_tools import crc
from gen.compose.tension import Registry
from gen.compose.tension import apply as tension_apply
from gen.compose.tension import finalize as tension_finalize
from gen.compose.tension import plan as tension_plan
from gen.compose.roster import sample_roster
from gen.compose.templates import TrackParams, sample_params
from gen.compose.theory import chord_symbol, key_name
from gen.compose.timeline import TimeGrid, constant_tempo, human_tempo
from gen.compose.variation import filter_rides, mini_breaks, velocity_lfos
from gen.score import ROLE_GROUP, Layer, Score, Section

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")
COMPOSE_VERSION = "pmgen-compose/1"
# Where the form (section sequence) comes from: "auto" = real song skeletons for pop / hip-hop /
# band (skeleton.py) and the rules of form.py for club music; "rules" = rules for every genre (the
# behaviour before skeletons existed, for A/B comparisons); "skeleton" = like auto, but an error
# instead of a silent fallback when the skeleton library is missing.
FORM_MODES = ("auto", "rules", "skeleton")
FORM_ENV = "PMGEN_FORM"  # default mode of compose() when `form` is not passed
TENSION_ENV = "PMGEN_TENSION"  # "off": no tension devices in pop / hip-hop / band (tension.py)
SR = 44100

# Parameter defaults (value outside any ramp) for automation.
AUTO_DEFAULT = {"cutoff": 1.0, "hpf": 0.0, "gain_db": 0.0, "riser": 0.0, "sweep": 0.0}


class Ctx:
    """Shared state of one composition run."""

    def __init__(self, rng: np.random.Generator, params: TrackParams, sections: list[SectionPlan],
                 grid: TimeGrid, chords: ChordTrack):
        self.rng = rng
        self.params = params
        self.sections = sections
        self.grid = grid
        self.chords = chords
        self.n_bars = grid.n_bars
        self.parts: dict[str, Part] = {}
        self.on: dict[str, np.ndarray] = {}
        self.styles: dict[str, str] = {}
        self.events: list[dict[str, Any]] = []
        self.principles: list[dict[str, Any]] = []
        self.meta_info: dict[str, Any] = {}
        self._ramps: dict[tuple[str, str], list[tuple]] = {}
        self._sec_of_bar = np.zeros(self.n_bars, dtype=np.int64)
        for i, s in enumerate(sections):
            self._sec_of_bar[s.start_bar:s.start_bar + s.n_bars] = i

    # ── Lookups ──
    def section_of(self, bar: int) -> SectionPlan:
        """Section containing a bar."""
        return self.sections[int(self._sec_of_bar[min(max(bar, 0), self.n_bars - 1)])]

    def is_on(self, lid: str, bar: int) -> bool:
        """True when the layer is arranged in the bar (False outside the track)."""
        return 0 <= bar < self.n_bars and lid in self.on and bool(self.on[lid][bar])

    def any_drums(self, bar: int) -> bool:
        """True when any drum part (except the crash) plays in the bar."""
        return any(lid.startswith("drums.") and p.role != "crash" and bar in p.bars for lid, p in self.parts.items())

    def pkey(self, bar: int, name: str, phase: Any, content: str) -> str:
        """Pitch base key: '<name>:<harmonic group>@<phase>|<content>'."""
        return f"{name}:{self.section_of(bar).harm}@{phase}|{content}"

    # ── Writing ──
    def add_part(self, lid: str, role: str, oneshot: bool = False) -> Part:
        """Create a part (and its activity row) when missing."""
        if lid not in self.parts:
            self.parts[lid] = Part(id=lid, role=role, n_bars=self.n_bars, oneshot=oneshot)
            if lid not in self.on:
                self.on[lid] = np.zeros(self.n_bars, dtype=bool)
        return self.parts[lid]

    def gradual(self, lid: str, facet: str, param: str, t0: float, t1: float, v0: float, v1: float,
                reset_at: float | None = None, device: int | None = None, fields: dict | None = None) -> bool:
        """Register a gradual change (automation ramp + label events). `device` = id of the
        tension device the ramp belongs to (tension.py; `device_id` of the events); `fields` =
        further label fields of both events (scenario controls: `tension: False`, `scenario`).
        Returns False when nothing was registered (unknown layer, empty span, overlap with
        another ramp)."""
        if lid not in self.parts or t1 <= t0:
            return False
        ramps = self._ramps.setdefault((lid, param), [])
        if any(not (t1 <= r[0] or t0 >= r[1]) for r in ramps):
            return False  # never overlap two ramps of the same parameter
        ramps.append((t0, t1, v0, v1, reset_at))
        # Note-level ramps ("roll", "velocity", "register", fx "riser"/"sweep" intensity) only produce
        # label events; parameters known in AUTO_DEFAULT also become automation curves.
        extra = {} if device is None else {"device_id": int(device)}
        extra.update(fields or {})
        self.events.append({"t": t0, "type": "gradual_start", "layer": lid, "facet": facet, "param": param,
                            "t_end": t1, "from": v0, "to": v1, **extra})
        self.events.append({"t": t1, "type": "gradual_end", "layer": lid, "facet": facet, "param": param,
                            "t_start": t0, "from": v0, "to": v1, **extra})
        return True

    def can_ramp(self, lid: str, param: str, t0: float, t1: float) -> bool:
        """True when no registered ramp of the parameter overlaps [t0, t1]."""
        return lid in self.parts and not any(not (t1 <= r[0] or t0 >= r[1]) for r in self._ramps.get((lid, param), []))

    def principle(self, kind: str, layers: list[str], bars: list[int], **kw: Any) -> None:
        """Record a named construction principle over a set of bars."""
        self.principles.append({"type": kind, "layers": layers, "bars": [int(b) for b in bars], **kw})

    def build_automation(self) -> None:
        """Turn registered ramps into breakpoint curves on the parts."""
        for (lid, param), ramps in self._ramps.items():
            if param not in AUTO_DEFAULT:
                continue
            default = AUTO_DEFAULT[param]
            prev = default
            pts: list[tuple[float, float]] = []
            for t0, t1, v0, v1, reset in sorted(ramps):
                pts += [(t0 - 1e-3, prev), (t0, v0), (t1, v1)]
                prev = v1
                if reset is not None:
                    pts.append((max(reset, t1) + 1e-3, default))
                    prev = default
            pts = [(max(0.0, t), v) for t, v in pts]
            self.parts[lid].automate(param, pts)


# ── Construction helpers ─────────────────────────────────────────────────────


def _grid(rng: np.random.Generator, params: TrackParams, sections: list[SectionPlan],
          holds: list[dict] | None = None) -> tuple[TimeGrid, list[dict], float]:
    """Time grid with the genre's tempo model; returns (grid, tempo events, t0). `holds` =
    ritardandi before a section start planned by tension.py (band feel only)."""
    n_bars = sum(s.n_bars for s in sections)
    t0 = float(tnormal(rng, 0.25, 0.2, 0.02, 0.8))  # lead-in silence before the first downbeat
    if params.feel == "band":
        bt, tev = human_tempo(rng, params.bpm, params.bpb, [(s.start_bar, s.n_bars, s.kind) for s in sections], t0, n_bars,
                              holds=holds)
    else:
        bt, tev = constant_tempo(params.bpm, n_bars * params.bpb, t0), []
    return TimeGrid(params.bpb, params.ts[1], n_bars, bt), tev, t0


def _call_response(ctx: Ctx, lead: str, answer: str) -> dict[str, dict[int, bool]]:
    """Masks for call (first half of each phrase) and response (second half)."""
    masks: dict[str, dict[int, bool]] = {lead: {}, answer: {}}
    bars = []
    for sec in ctx.sections:
        if sec.kind not in ("chorus", "drop", "verse", "groove"):
            continue
        L = sec.phrase_len
        for i in range(sec.n_bars):
            b = sec.start_bar + i
            first = (i % L) < L // 2
            masks[lead][b] = first
            masks[answer][b] = not first
            if ctx.on[lead][b] and ctx.on[answer][b]:
                bars.append(b)
    if bars:
        ctx.principle("call_response", [lead, answer], bars)
    return masks


def _section_events(ctx: Ctx) -> None:
    """Section boundary, build-up start and drop events."""
    g = ctx.grid
    for s in ctx.sections:
        t = g.bar_start(s.start_bar)
        ctx.events.append({"t": t, "type": "section", "name": s.name, "kind": s.kind, "bar": s.start_bar})
        if s.state == "buildup":
            ctx.events.append({"t": t, "type": "buildup_start", "bar": s.start_bar,
                               "t_drop": g.bar_end(s.start_bar + s.n_bars - 1)})
        if s.drop:
            ctx.events.append({"t": t, "type": "drop", "bar": s.start_bar})


def _ending(ctx: Ctx) -> None:
    """Final hit: in the last bar every layer plays one long note / hit on the downbeat."""
    last = ctx.sections[-1]
    if "ending" not in last.flags:
        return
    bar = ctx.n_bars - 1
    for part in ctx.parts.values():
        if bar not in part.bars or not part.bars[bar]:
            continue
        first = [e for e in part.bars[bar] if abs(e.pos) < 1e-6]
        if not first:
            continue
        for e in first:
            e.dur = ctx.params.bar_beats * (1.5 if part.pitched else 1.0)
        part.deviate(bar, "ending", keep=lambda e: abs(e.pos) < 1e-6)
    if "drums.crash" in ctx.parts:
        from gen.compose.drums import _ev  # local import: drums helper
        crash = ctx.parts["drums.crash"]
        crash.put(bar, [_ev("crash", 0.0, 2)], "crash@0")
        crash.deviate(bar, "ending")


# ── Template parameters + form ───────────────────────────────────────────────


def plan(rng: np.random.Generator, genre: str, form: str | None = None,
         force_ts: tuple[int, int] | None = None) -> tuple[TrackParams, list[SectionPlan], dict[str, Any]]:
    """Track parameters, section plan and the form record (`Score.meta["form"]`).

    Real forms (pop / hip-hop / band unless `form="rules"`): a skeleton fitting the template's
    meter and drum style is drawn; the tempo and the length are the song's (tempo jitter of a few
    percent), replacing the template's own tempo and length draws. Rule-based forms: the template
    tempo and length, fitted by form.py.
    """
    mode = form if form is not None else os.environ.get(FORM_ENV, "auto")
    if mode not in FORM_MODES:
        raise ValueError(f"unknown form mode {mode!r} (expected one of {FORM_MODES})")
    params = sample_params(rng, genre, force_ts)  # (`force_ts`: scenario controls, a requested meter)
    info: dict[str, Any] = {"mode": mode, "source": "rules"}
    if mode != "rules" and genre in skeleton.SKELETON_GENRES:
        if not skeleton.available():
            if mode == "skeleton":
                raise FileNotFoundError(f"skeleton library missing in {skeleton.FORMS_DIR}; build it: {skeleton.REBUILD}")
            skeleton.warn_missing()
            info["fallback"] = "library_missing"
        else:
            got = skeleton.draw(rng, params)
            if got is None:
                info["fallback"] = "too_few_skeletons"  # e.g. 3/4: rule-based form
            else:
                sk = got["skeleton"]
                params.bpm = float(got["bpm"])
                sections = finish(rng, skeleton.to_sections(rng, genre, sk, got["mult"]), genre)
                n_bars = sum(s.n_bars for s in sections)
                params.target_s = float(n_bars * params.bar_beats * 60.0 / params.bpm)
                info.update({"source": "harmonix", "skeleton_id": sk["id"], "skeleton_genre": sk["genre_hx"],
                             "skeleton_bpm": sk["bpm"], "skeleton_bars": sk["bars"], "bar_multiplier": got["mult"],
                             "tempo_jitter": got["jitter"], "skeleton_form": skeleton.describe(sk)})
                return params, sections, info
    bar_s = params.bar_beats * 60.0 / params.bpm
    sections = plan_form(rng, genre, int(round(params.target_s / bar_s)))
    return params, sections, info


# ── Main entry ───────────────────────────────────────────────────────────────


def compose(genre: str, seed: int, form: str | None = None, tension: bool | None = None,
            scenario: Any = None, variant: str | None = None) -> Score:
    """Compose one track of `genre` deterministically from `seed`.

    `form`: "auto" (default; also settable for a whole run with the environment variable
    PMGEN_FORM), "rules" or "skeleton", see FORM_MODES. The same seed gives a different track in
    different form modes for pop / hip-hop / band; club genres do not depend on it.
    `tension`: write the tension devices of pop / hip-hop / band (tension.py); default on, off
    with False or the environment variable PMGEN_TENSION=off (A/B sets). The devices draw from
    their own random stream (`[seed, 2]`), so form, key, tempo, arrangement and base patterns of a
    seed are the same with and without them.
    `scenario`: scenario controls (scenario.py, README "Scenario controls"): a spec dict, the path
    of a spec JSON file or a list of scenario names; None (default) = the track exactly as before.
    `variant`: "a" / "b" of a paired spec (minimal pairs that differ in one span only).
    """
    if genre not in GENRES:
        raise ValueError(f"unknown genre {genre!r}")
    rng = np.random.default_rng([int(seed), 0])
    rng_preset = np.random.default_rng([int(seed), 1])
    # Scenario controls: `run` is None without a spec, and then nothing below differs from before.
    run = scenario_controls.start(scenario, genre, seed, variant)
    params, sections, form_info = plan(rng, genre, form, run.force_ts if run else None)
    if run:
        run.plan(params, sections)  # form edits (inserted / resized / removed sections)
    if tension is None:
        tension = os.environ.get(TENSION_ENV, "on").lower() not in ("off", "0", "false")
    tplan = tension_plan(np.random.default_rng([int(seed), 2]), params, sections) if tension else None
    if run and tplan:
        run.tension_plan(tplan, sections)  # transitions a scenario writes itself; paired variants
    grid, tempo_events, t0 = _grid(rng, params, sections, tplan.holds if tplan else None)
    if run:
        grid = run.warp(grid, params, sections, tempo_events)  # tempo ramps, rubato
    chords = build_chords(rng, params, sections)
    ctx = Ctx(rng, params, sections, grid, chords)

    # Roster and arrangement.
    fades: list[tuple[str, int, int]] = []  # early entries of sustained layers (stagger.py)
    if genre == "band":  # explicit band arrangement (band.py)
        roster = band_roster(rng)
        if run:
            roster = run.roster(genre, roster)  # a requested line-up (acoustic, drumless)
        ctx.meta_info["band_dynamics"] = []
        ctx.on = arrange_band(rng, sections, roster, ctx.meta_info["band_dynamics"])
    else:
        roster = sample_roster(rng, genre)
        if run:
            roster = run.roster(genre, roster)
        ctx.on = arrange(rng, sections, roster, live_kit=params.live_drums, genre=genre, fades=fades)
    for spec, style in roster:
        ctx.add_part(spec.id, spec.role, oneshot=spec.oneshot)
        ctx.styles[spec.id] = style
    for lid, b0, b1 in fades:  # a layer that comes in before its section fades in
        ctx.gradual(lid, "dynamics", "gain_db", grid.bar_start(b0), grid.bar_start(b1), -18.0, 0.0)
    if run:
        run.arrange(ctx)  # arrangement edits (which layer plays in which bar)

    # Swing applies to all programmed grid parts (groove quantise); band timing comes from GMD.
    unit = 0.5 if (params.drum_style == "boombap" and chance(rng, 0.5)) else 0.25
    for lid, part in ctx.parts.items():
        if params.feel != "band" and not lid.startswith(("fx.", "keys.pad")):
            part.swing, part.swing_unit = params.swing, unit

    compose_drums(ctx)
    if genre == "band":
        compose_band(ctx)
    for lid in [l for l in ctx.parts if l.startswith("bass.") and genre != "band"]:
        compose_bass(ctx, ctx.parts[lid], ctx.styles.get(lid, "root8"))
    for lid in [l for l in ctx.parts if (l.startswith(("keys.", "guitar.strum")) or l == "synth.arp") and genre != "band"]:
        compose_keys(ctx, ctx.parts[lid], ctx.styles.get(lid, "pad"))

    # Melodic layers (+ optional call and response between lead and a second melodic layer).
    melodic = [l for l in ctx.parts if l.startswith(("vocal.", "synth.lead", "synth.pluck", "guitar.riff"))
               and ctx.styles.get(l) != "double" and genre != "band"]
    masks: dict[str, dict[int, bool]] = {}
    leads = [l for l in melodic if l.startswith(("vocal.lead", "synth.lead"))]
    answers = [l for l in melodic if l.startswith(("synth.pluck", "guitar.riff", "synth.lead")) and l not in leads[:1]]
    if leads and answers and ctx.styles.get(leads[0]) != "rap" and chance(rng, 0.35):
        masks = _call_response(ctx, leads[0], answers[0])
    for lid in melodic:
        compose_melody(ctx, ctx.parts[lid], ctx.styles.get(lid, "lead_motif"), masks.get(lid))
    for lid in [l for l in ctx.parts if ctx.styles.get(l) == "double" and genre != "band"]:
        src = ctx.parts.get("vocal.lead")
        if src is not None:
            double_of(ctx, ctx.parts[lid], src)

    mini_breaks(ctx)
    compose_fx(ctx)
    filter_rides(ctx)
    velocity_lfos(ctx)
    reg = None
    if tplan is not None:
        reg = tension_apply(ctx, tplan)  # pop / hip-hop / band: lifts, builds, stops ... with their labels
    if run:
        # Note edits and their labels; club tracks get a device registry of their own here.
        reg = reg if reg is not None else Registry(ctx, np.random.default_rng([int(seed), 2, 1]))
        run.apply(ctx, reg)
        if reg.devices or "tension" in ctx.meta_info:
            tension_finalize(ctx, reg)
    _ending(ctx)
    _section_events(ctx)
    for ev in tempo_events:
        ctx.events.append({"t": grid.bar_start(ev["bar"]), **ev})
    ctx.build_automation()

    # Realisation.
    # Paired variants (`stable`): every layer and bar is realised from its own random generator,
    # so whatever is equal in the two variants before this point is equal in the score.
    stable = bool(run and run.stable)
    hum = Humanizer(ctx, stable_seed=int(seed) if stable else None)
    hum.measure_drums(ctx.parts)
    layers: list[Layer] = []
    facets: dict[str, Any] = {}
    for lid in sorted(ctx.parts):
        part = ctx.parts[lid]
        notes = hum.realise(part)
        if not notes:
            continue
        assert ROLE_GROUP[part.role] == part.group, (lid, part.role)
        # (stable: preset, level and pan of a layer do not depend on which other layers exist)
        mix_rng = np.random.default_rng([int(seed), 6, crc(lid)]) if stable else rng
        inst = {"role": part.role,
                "preset": _preset(part.role, genre, np.random.default_rng([int(seed), 1, crc(lid)]) if stable else rng_preset)}
        gain = float(tnormal(mix_rng, 0.0, 1.5, -4.0, 3.0))
        if ctx.styles.get(lid) == "double":
            # A vocal double sits well under the lead (mixing practice, estimate: 5-11 dB).
            gain -= float(tnormal(mix_rng, 8.0, 1.5, 5.0, 11.0))
        pan = 0.0 if part.role in ("kick", "snare", "bass", "sub_bass", "vocal", "clap") else float(tnormal(mix_rng, 0.0, 0.3, -0.7, 0.7))
        side = None
        if genre in ("house", "techno") and lid in ("bass.main", "keys.chords", "keys.pad", "synth.arp") and "drums.kick" in ctx.parts \
                and chance(mix_rng, 0.6):
            side = {"source": "drums.kick", "depth_db": float(tnormal(mix_rng, 6.0, 2.0, 2.0, 12.0)),
                    "release_s": float(tnormal(mix_rng, 0.15, 0.05, 0.05, 0.3))}
        layers.append(Layer(id=lid, role=part.role, instrument=inst, notes=notes, automation=dict(part.automation),
                            gain_db=gain, pan=pan, sidechain=side))
        facets[lid] = part.bookkeeping()

    # Global timing lists.
    bt = grid.beat_times
    last_note_end = max(n.t + n.dur for lay in layers for n in lay.notes)
    duration = float(max(grid.end, last_note_end) + tnormal(rng, 1.8, 0.6, 0.8, 3.0))
    beat_times = [float(x) for x in bt[:-1]]
    beat_in_bar = [i % params.bpb + 1 for i in range(len(beat_times))]
    downbeats = [beat_times[i] for i in range(0, len(beat_times), params.bpb)]
    score_sections = [Section(name=s.name, kind=s.kind, start_bar=s.start_bar, n_bars=s.n_bars,
                              t_start=grid.bar_start(s.start_bar), t_end=grid.bar_end(s.start_bar + s.n_bars - 1),
                              energy=float(s.energy)) for s in sections]
    chord_list = []
    for sp in chords.spans:
        bar, pos = divmod(sp.beat, params.bpb)
        ebar, epos = divmod(sp.beat + sp.beats, params.bpb)
        chord_list.append({"t": grid.t(int(bar), pos), "t_end": grid.t(int(ebar), epos), "root": sp.root,
                           "quality": sp.quality, "symbol": chord_symbol(sp.root, sp.quality), "numeral": sp.numeral,
                           "pitches": [60 + ((pc - 0) % 12) for pc in sp.pcs]})
    ctx.events.sort(key=lambda e: (e["t"], e["type"]))
    meta = {
        "version": COMPOSE_VERSION,
        "template": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(params).items()},
        "n_bars": grid.n_bars,
        "t0": t0,
        "grid_end": grid.end,
        "bar_beats": params.bar_beats,
        "sections_plan": [{"name": s.name, "kind": s.kind, "state": s.state, "drop": s.drop, "flags": sorted(s.flags),
                           "phrase_len": s.phrase_len, "harm": s.harm, "start_bar": s.start_bar, "n_bars": s.n_bars}
                          for s in sections],
        "facets": facets,
        "principles": ctx.principles,
        "form": form_info,
        "humanize": {"feel": params.feel, "swing": params.swing, "late_snare_s": hum.late_snare,
                     "machine_jitter_s": hum.machine_jitter},
        **ctx.meta_info,
    }
    if run:
        meta.update(run.record(grid))  # `scenarios` (what was requested / written) and `pair`
    return Score(seed=int(seed), genre=genre, sr=SR, duration_s=duration, time_signature=tuple(params.ts),
                 beat_times=beat_times, beat_in_bar=beat_in_bar, downbeat_times=downbeats, tempo_bpm=float(params.bpm),
                 tatum_per_beat=params.tatum,
                 key={"tonic": params.tonic, "mode": params.mode, "name": key_name(params.tonic, params.mode)},
                 chords=chord_list, sections=score_sections, layers=layers, events=ctx.events, master={}, meta=meta)


def _preset(role: str, genre: str, rng: np.random.Generator) -> dict:
    """Instrument preset from the renderer (opaque to composition)."""
    from gen.render.presets import make_preset  # renderer-owned; imported lazily

    return make_preset(role, genre, rng)

