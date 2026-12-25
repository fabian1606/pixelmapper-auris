"""Transition effects and automation: risers, noise sweeps, impacts,
downlifters, build-up high-pass filters, breakdown low-pass filters,
filtered intros, slow techno filter movements and fade-outs.

Every automation ramp is registered as a gradual change (`ctx.gradual`) so
the labels know its layer, facet, parameter, start and end exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gen.compose.part import ACCENT, NORMAL, Ev
from gen.compose.rand import chance, pick, tnormal

if TYPE_CHECKING:
    from gen.compose.composer import Ctx


def _oneshot(ctx: "Ctx", lid: str, bar: int, pos: float, beats: float, pitch: int = 60, tag: str = "fx") -> None:
    """Put a single long fx note into a one-shot layer."""
    part = ctx.parts.get(lid)
    if part is None or not (0 <= bar < ctx.n_bars):
        return
    ev = Ev(pos=pos, dur=beats, pitch=pitch, acc=ACCENT if tag == "impact" else NORMAL, tags=(tag,))
    if bar in part.bars:
        part.bars[bar].append(ev)
        part.rhythm[bar] = part.rhythm[bar] + "+"
    else:
        part.put(bar, [ev], f"{tag}:{beats:g}@0")


def compose_fx(ctx: "Ctx") -> None:
    """Transition effects and automation for the whole track."""
    p = ctx.params
    rng = ctx.rng
    g = ctx.grid
    secs = ctx.sections
    club = p.genre in ("house", "techno", "dnb")
    for i, sec in enumerate(secs):
        a, n = sec.start_bar, sec.n_bars
        t0, t1 = g.bar_start(a), g.bar_end(a + n - 1)
        nxt = secs[i + 1] if i + 1 < len(secs) else None
        if sec.state == "buildup":
            # Riser over the build (or its last 4-8 bars), noise sweep, hpf on drums and bass.
            rb = min(n, pick(rng, [n, 8, 4], [0.6, 0.25, 0.15]))
            if "fx.riser" in ctx.parts:
                _oneshot(ctx, "fx.riser", a + n - rb, 0.0, rb * p.bar_beats, tag="riser")
                ctx.gradual("fx.riser", "timbre", "riser", g.bar_start(a + n - rb), t1, 0.0, 1.0)
            if "fx.sweep" in ctx.parts and chance(rng, 0.6):
                sb = min(n, pick(rng, [2, 4, 8]))
                _oneshot(ctx, "fx.sweep", a + n - sb, 0.0, sb * p.bar_beats, tag="sweep")
                ctx.gradual("fx.sweep", "timbre", "sweep", g.bar_start(a + n - sb), t1, 0.0, 1.0)
            if club or chance(rng, 0.4):
                hp_to = tnormal(rng, 0.55, 0.15, 0.25, 0.85)
                for lid in list(ctx.parts):
                    if (lid.startswith("bass.") or lid in ("drums.kick", "drums.hat_closed", "keys.pad", "keys.chords")) \
                            and any(ctx.on[lid][a:a + n]):
                        ctx.gradual(lid, "timbre", "hpf", t0, t1, 0.0, hp_to, reset_at=t1)
        if sec.drop or (sec.kind in ("drop",) and i > 0 and secs[i - 1].state == "buildup"):
            if "fx.impact" in ctx.parts:
                _oneshot(ctx, "fx.impact", a, 0.0, 2 * p.bar_beats, pitch=36, tag="impact")
        if sec.state == "breakdown" and club:
            # Low-pass on chords / pads opening through the break.
            # (A bass line that keeps running through the break is filtered down the same way.)
            for lid in ("keys.chords", "keys.pad", "keys.piano", "synth.arp", "bass.main"):
                if lid in ctx.parts and any(ctx.on[lid][a:a + n]):
                    lo = tnormal(rng, 0.3, 0.1, 0.1, 0.5)
                    ctx.gradual(lid, "timbre", "cutoff", t0, t1, lo, pick(rng, [0.7, 1.0]), reset_at=t1)
            if "fx.downlifter" in ctx.parts and i > 0 and secs[i - 1].kind in ("drop", "groove"):
                _oneshot(ctx, "fx.downlifter", a, 0.0, pick(rng, [2, 4]) * p.bar_beats, tag="downlifter")
        if "filtered" in sec.flags:
            for lid in ctx.parts:
                if any(ctx.on[lid][a:a + n]) and not lid.startswith("fx."):
                    ctx.gradual(lid, "timbre", "cutoff", t0, t1, tnormal(rng, 0.2, 0.08, 0.05, 0.35), 1.0)
        if p.genre == "techno" and sec.n_bars >= 16 and sec.kind in ("groove", "drop", "intro"):
            # Slow filter movement on the sequence: open over 8-32 bars, sometimes close again.
            lid = "synth.arp" if "synth.arp" in ctx.parts else None
            if lid and any(ctx.on[lid][a:a + n]):
                ln = min(n, pick(rng, [8, 16, 32]))
                s = a + int(rng.integers(0, max(1, n - ln + 1)) // 8 * 8)
                v0, v1 = sorted([tnormal(rng, 0.3, 0.1, 0.1, 0.5), tnormal(rng, 0.8, 0.1, 0.55, 1.0)])
                if chance(rng, 0.35):
                    v0, v1 = v1, v0
                ctx.gradual(lid, "timbre", "cutoff", g.bar_start(s), g.bar_end(s + ln - 1), v0, v1)
        if p.genre == "house" and sec.kind == "groove" and "keys.chords" in ctx.parts and chance(rng, 0.3):
            if any(ctx.on["keys.chords"][a:a + n]):
                ctx.gradual("keys.chords", "timbre", "cutoff", t0, g.bar_end(a + min(n, 16) - 1), 0.35, 1.0)
        # Club phrases: a short noise sweep into many 8-bar boundaries inside long sections.
        if club and "fx.sweep" in ctx.parts and sec.kind in ("groove", "drop", "intro", "outro") and n >= 16:
            for k in range(8, n, 8):
                if chance(rng, 0.35):
                    sb = int(pick(rng, [1, 2], [0.6, 0.4]))
                    t_a, t_b = g.bar_start(a + k - sb), g.bar_start(a + k)
                    if ctx.can_ramp("fx.sweep", "sweep", t_a, t_b):
                        _oneshot(ctx, "fx.sweep", a + k - sb, 0.0, sb * p.bar_beats, tag="sweep")
                        ctx.gradual("fx.sweep", "timbre", "sweep", t_a, t_b, 0.0, 1.0)
        # Song transitions: short sweep before a chorus in pop.
        if p.genre == "pop" and nxt is not None and nxt.kind == "chorus" and "fx.sweep" in ctx.parts and chance(rng, 0.4):
            _oneshot(ctx, "fx.sweep", a + n - 1, 0.0, p.bar_beats, tag="sweep")
            ctx.gradual("fx.sweep", "timbre", "sweep", g.bar_start(a + n - 1), t1, 0.0, 1.0)
    # Pad fade-in in long intros, fade-out at the end of some songs.
    last = secs[-1]
    if not club and "ending" not in last.flags and chance(rng, 0.3):
        t0, t1 = g.bar_start(last.start_bar), g.bar_end(last.start_bar + last.n_bars - 1)
        for lid in list(ctx.parts):
            if any(ctx.on[lid][last.start_bar:]):
                ctx.gradual(lid, "dynamics", "gain_db", t0, t1, 0.0, -40.0)
        ctx.meta_info["fade_out"] = True
