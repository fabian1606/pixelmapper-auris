"""Realisation of planned events: grid time, swing, micro-timing, velocity.

Feels (per track, `TrackParams.feel`):
  machine  quantised programming: swing only (+ sub-ms jitter on some tracks),
           velocities from accent classes with a small spread
  loose    programmed but played-in hip-hop / pop: swing, a "late snare /
           drunk" offset per track, per-bar drift and per-hit jitter
  band     full human timing: GMD performances keep their measured offsets;
           every other player follows the drummer's per-bar timing (the
           ensemble drift) with an own bias and jitter
Jitter sizes for the band feel come from GMD statistics (stats.json
"drift": per-bar ensemble drift ~10 ms, per-hit jitter ~14 ms for drums);
non-drum spreads are estimates (bass 9 ms, guitar 11 ms, keys 10 ms,
vocal 20 ms; vocals are the loosest part of a band).
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING

import numpy as np

from gen.compose import gmd
from gen.compose.part import ACCENT, GHOST, Part
from gen.compose.rand import chance, tnormal
from gen.compose.timeline import swing_shift
from gen.compose.variation import vel_factor
from gen.score import Note

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

BASE_VEL = {GHOST: 0.32, 1: 0.7, ACCENT: 0.9}
# Own timing spread (ms) of non-drum players in the band feel; bias = laid back (+) / pushed (-).
PLAYER_SD_MS = {"bass": 9.0, "guitar": 11.0, "keys": 10.0, "vocal": 20.0, "synth": 8.0}


class Humanizer:
    """Per-track timing and velocity model."""

    def __init__(self, ctx: "Ctx", stable_seed: int | None = None):
        """`stable_seed` (paired variants of the scenario controls): every (layer, bar) draws its
        micro-timing and velocities from its own generator, so a bar that is the same in two
        variants of a track is realised identically whatever the other bars contain."""
        self.ctx = ctx
        rng = ctx.rng
        self.stable_seed = stable_seed
        self._r = ctx.rng  # generator of the per-note draws (replaced per bar in stable mode)
        p = ctx.params
        self.feel = p.feel
        self.machine_jitter = 0.0012 if chance(rng, 0.3) else 0.0
        bar_sd, lag1, hit_sd = gmd.drift_params("rock" if p.genre == "band" else "hiphop")
        self.hit_sd = hit_sd / 1000.0
        # Ensemble drift per bar (AR(1)); used by every player in band / loose feels.
        n = ctx.n_bars + 1
        sd = bar_sd / 1000.0 * (1.0 if self.feel == "band" else 0.4)
        d = np.zeros(n)
        for b in range(1, n):
            d[b] = lag1 * d[b - 1] + rng.normal(0, sd) * np.sqrt(1 - lag1**2)
        self.drift = d
        # Loose feel: per-track "late snare" and kick push, hat looseness (s).
        self.late_snare = tnormal(rng, 0.015, 0.008, 0.0, 0.035) if self.feel == "loose" else 0.0
        self.kick_push = tnormal(rng, -0.004, 0.006, -0.02, 0.008) if self.feel == "loose" else 0.0
        self.bias = {g: tnormal(rng, 0.003, 0.006, -0.01, 0.015) for g in PLAYER_SD_MS}
        self.vel_sd = {"machine": 0.035, "loose": 0.06, "band": 0.07}[self.feel]
        self.drum_bar_mean: dict[int, float] = {}

    def _offset(self, part: Part, bar: int, pos: float, ev_off: float | None, beat_s: float) -> float:
        """Micro-timing (s) of one event, excluding swing and strum."""
        rng = self._r
        p = self.ctx.params
        grp = part.group
        if ev_off is not None:  # performed (GMD): measured offset + tiny per-repeat jitter
            return ev_off * beat_s + rng.normal(0, 0.002)
        if self.feel == "machine":
            return rng.normal(0, self.machine_jitter) if self.machine_jitter else 0.0
        if grp == "drums":
            if self.feel == "loose":
                base = self.drift[bar]
                if part.role in ("snare", "clap"):
                    base += self.late_snare
                elif part.role == "kick":
                    base += self.kick_push
                return base + rng.normal(0, 0.006)
            # Band feel without a GMD performance (written fills, fallback patterns): GMD cell stats.
            c = gmd.cell("rock", p.bpm, part.role, int(round(pos * 4)) % 16) if p.ts == (4, 4) else None
            mean = c[1] / 1000.0 if c else 0.0
            sd = min(c[3] * 0.6, 20.0) / 1000.0 if c else self.hit_sd
            return self.drift[bar] + mean + rng.normal(0, sd)
        if grp == "fx":
            return 0.0
        sd = PLAYER_SD_MS.get(grp, 10.0) / 1000.0 * (1.0 if self.feel == "band" else 0.5)
        follow = self.drum_bar_mean.get(bar, self.drift[bar]) if self.feel == "band" else self.drift[bar]
        return 0.7 * follow + self.bias.get(grp, 0.0) + rng.normal(0, sd)

    def _velocity(self, part: Part, acc: int, vel: float | None, bar: int = 0, pos: float = 0.0) -> float:
        """Velocity 0..1 from an explicit value or the accent class, times the part's slow
        level movement (`info["vel_lfo"]`, variation.py).

        Band feel: players dig in harder in high-energy sections (x 0.88..1.12 with the
        section energy), so dynamics build through the song.
        """
        rng = self._r
        base = vel if vel is not None else BASE_VEL[acc] * part.info.get("vel_scale", 1.0)
        if self.feel == "band" and part.group != "fx":
            base *= 0.82 + 0.3 * self.ctx.section_of(bar).energy
        base *= vel_factor(part.info, bar, pos, self.ctx.params.bar_beats)
        sd = 0.03 if vel is not None else self.vel_sd
        return float(np.clip(base + rng.normal(0, sd), 0.05, 1.0))

    def realise(self, part: Part) -> list[Note]:
        """All notes of a part, sorted by time."""
        g = self.ctx.grid
        out: list[Note] = []
        for bar in sorted(part.bars):
            if self.stable_seed is not None:
                self._r = np.random.default_rng([self.stable_seed, 5, zlib.crc32(part.id.encode()), bar])
            for ev in part.bars[bar]:
                grid_t = g.t(bar, ev.pos)
                beat_s = g.beat_len(bar, ev.pos)
                off = self._offset(part, bar, ev.pos, ev.off, beat_s)
                if part.swing > 0.5 and ev.off is None:
                    off += swing_shift(ev.pos % 1.0, part.swing, part.swing_unit) * beat_s
                off += ev.strum
                t = max(0.0, grid_t + off)
                dur = max(0.02, g.t(bar, ev.pos + ev.dur) - grid_t)
                tags = list(ev.tags)
                if ev.acc == ACCENT and "accent" not in tags:
                    tags.append("accent")
                elif ev.acc == GHOST and "ghost" not in tags:
                    tags.append("ghost")
                out.append(Note(t=float(t), dur=float(dur), pitch=int(ev.pitch), vel=self._velocity(part, ev.acc, ev.vel, bar, ev.pos),
                                grid_t=float(grid_t), tags=tags))
        out.sort(key=lambda n: (n.t, n.pitch))
        return out

    def measure_drums(self, parts: dict[str, Part]) -> None:
        """Per-bar mean offset of the performed drums (others follow it in band feel)."""
        g = self.ctx.grid
        acc: dict[int, list[float]] = {}
        for lid, part in parts.items():
            if not lid.startswith("drums.") or part.role not in ("kick", "snare", "hat_closed", "ride"):
                continue
            for bar, evs in part.bars.items():
                for ev in evs:
                    if ev.off is not None:
                        acc.setdefault(bar, []).append(ev.off * g.beat_len(bar, ev.pos))
        self.drum_bar_mean = {b: float(np.mean(v)) for b, v in acc.items() if v}
