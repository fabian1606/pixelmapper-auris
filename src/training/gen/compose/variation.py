"""Variation inside a groove: what a producer does so that a loop is not the same bar 64 times.

  expand_cycle     a one-bar drum pattern becomes a 2 / 4 / 8-bar clip with small written edits
                   (a ghost note, a left-out hit, a moved accent, percussion that only answers in
                   the second half of the clip, a pickup before the clip repeats). The edits are
                   phases of the pattern, so the labels see one pattern with a longer period.
  one_offs         probability hits: single extra ghost notes and left-out hits in hats and
                   percussion (sequencer "probability" / "conditional" steps, or hand-edited
                   clips); every one is a labelled deviation.
  mutes            hip-hop / pop: the drums drop out for the last beats or the last bar of a phrase
                   (the "beat drop" before the next line), labelled as an omit deviation.
  velocity LFO     hats, shakers, percussion and sequences get a slow level movement over a few
                   bars (velocity automation, an LFO on the hat level); `Part.info["vel_lfo"]`,
                   applied by the humaniser.
  filter_rides     slow low-pass movements on bass, chords and sequences through long sections
                   (the filter knob is the main performance control of club music); registered as
                   gradual timbre changes.

Probabilities are estimates from production practice; the aim (benchmark: near-exact bar copies
1 % and neighbouring-bar similarity 0.60 in real club music) is that most bars differ from their
neighbours in a detail while the groove holds for the whole section.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gen.compose.part import GHOST, Ev
from gen.compose.rand import chance, pick, tnormal

if TYPE_CHECKING:
    from gen.compose.composer import Ctx

CLUB = ("house", "techno", "dnb")
# Clip length weights (1 = the pattern stays as written) per role class.
CYCLE_W = {"keeper": ([1, 2, 4, 8], [0.1, 0.2, 0.45, 0.25]), "perc": ([1, 2, 4, 8], [0.1, 0.2, 0.45, 0.25]),
           "backbeat": ([1, 4, 8], [0.35, 0.4, 0.25]), "kick": ([1, 4, 8], [0.7, 0.2, 0.1])}
ROLE_CLASS = {"hat_closed": "keeper", "shaker": "keeper", "ride": "keeper", "tambourine": "keeper", "hat_open": "perc",
              "perc": "perc", "rim": "perc", "clap": "backbeat", "snare": "backbeat", "kick": "kick"}
# One-off probability per bar (extra ghost or left-out hit) for time-keepers and percussion.
ONE_OFF_P = {"house": 0.28, "techno": 0.28, "dnb": 0.25, "hiphop": 0.14, "pop": 0.12, "band": 0.06}
ONE_OFF_ROLES = ("hat_closed", "perc", "shaker", "ride", "rim", "hat_open", "tambourine")
VEL_LFO_ROLES = ("hat_closed", "hat_open", "shaker", "perc", "ride", "rim", "tambourine", "arp", "chords", "pluck")


# ── Multi-bar clips ──────────────────────────────────────────────────────────


def _edit(rng: np.random.Generator, bar: str, cls: str, last: bool) -> str:
    """One small written edit of a pattern bar (see module docstring)."""
    s = list(bar)
    hits = [i for i, c in enumerate(s) if c != "."]
    free = [i for i, c in enumerate(s) if c == "."]
    odd_free = [i for i in free if i % 2 == 1] or free
    if cls == "kick":
        # Kicks stay put; before the clip repeats a ghost / pickup kick leads back into the 1.
        if last or not odd_free:
            i = len(s) - (1 if chance(rng, 0.5) else 2)
            if s[i] == ".":
                s[i] = "g" if i == len(s) - 1 else "x"
        else:  # (dnb break edits) an extra ghost kick somewhere off the beat
            s[int(pick(rng, odd_free))] = "g"
        return "".join(s)
    if cls == "backbeat":
        # A ghost / drag before or after the backbeat, mostly in the second half of the bar.
        cand = [i for i in odd_free if i > len(s) // 2] or odd_free
        if cand:
            s[int(pick(rng, cand))] = "g"
        return "".join(s)
    op = pick(rng, ["ghost", "omit", "accent", "double"], [0.35, 0.3, 0.15, 0.2] if not last else [0.25, 0.15, 0.1, 0.5])
    if op == "ghost" and odd_free:
        s[int(pick(rng, odd_free))] = "g"
    elif op == "omit" and len(hits) > 2:
        s[int(pick(rng, hits[1:]))] = "."
    elif op == "accent" and hits:
        i = int(pick(rng, hits))
        s[i] = "x" if s[i] == "X" else "X"
    elif free:  # double: a 16th pickup at the end of the bar
        tail = [i for i in free if i >= len(s) - 4]
        s[int(pick(rng, tail or free))] = "x"
    return "".join(s)


def expand_cycle(rng: np.random.Generator, role: str, bars: list[str], genre: str = "") -> list[str]:
    """A library pattern as a 2 / 4 / 8-bar clip with written edits (unchanged with some probability).
    Drum & bass edits its breaks more: kick and snare clips are longer and more bars are edited."""
    cls = ROLE_CLASS.get(role)
    if cls is None:
        return bars
    lens, w = CYCLE_W[cls]
    if genre == "dnb" and cls in ("kick", "backbeat"):
        lens, w = [1, 2, 4, 8], [0.2, 0.2, 0.35, 0.25]
    L = int(pick(rng, lens, w))
    if L <= len(bars):
        return bars
    out = [bars[i % len(bars)] for i in range(L)]
    if cls == "perc" and L >= 4 and chance(rng, 0.35):
        # Percussion that comes and goes: silent in the first half of the clip, answering in the second.
        for i in range(L // 2):
            out[i] = "." * len(out[i])
    # Which bars get an edit: always the last one, the others each with a role-dependent chance.
    p_other = {"keeper": 0.45, "perc": 0.4, "backbeat": 0.12, "kick": 0.0}[cls]
    if genre == "dnb" and cls in ("kick", "backbeat"):
        p_other = 0.35
    for i in range(L):
        if set(out[i]) == {"."}:
            continue
        if i == L - 1 or chance(rng, p_other):
            out[i] = _edit(rng, out[i], cls, last=i == L - 1)
    return out


def _comp_edit(rng: np.random.Generator, bar: str, add_char) -> str:
    """One edit of a comping / strumming bar: leave a hit out, add one, or play one a step early."""
    s = list(bar)
    hits = [i for i, c in enumerate(s) if c != "."]
    free = [i for i, c in enumerate(s) if c == "."]
    op = pick(rng, ["omit", "add", "early"], [0.35, 0.35, 0.3])
    early = [i for i in hits if i > 0 and s[i - 1] == "."]
    if op == "omit" and len(hits) > 2:
        s[int(pick(rng, hits[1:]))] = "."
    elif op == "early" and early:
        i = int(pick(rng, early))
        s[i - 1], s[i] = s[i], "."
    elif free:
        i = int(pick(rng, free))
        s[i] = add_char(i)
    return "".join(s)


def comp_clip(rng: np.random.Generator, rhythm: str, add_char=lambda i: "x") -> list[str]:
    """A comping rhythm as a 1 / 2 / 4-bar clip: players vary the figure from bar to bar (a
    left-out hit, an extra one, an anticipated one) and return to it. `add_char(step)` gives the
    character of an added hit (strums: down on the beat, up between)."""
    L = int(pick(rng, [1, 2, 4], [0.2, 0.35, 0.45]))
    out = [rhythm] * L
    for i in range(L):
        if L > 1 and (i == L - 1 or chance(rng, 0.35)):
            out[i] = _comp_edit(rng, rhythm, add_char)
    return out


# ── One-off hits and mutes ───────────────────────────────────────────────────


def one_offs(ctx: "Ctx", make_ev) -> None:
    """Single extra ghost notes / left-out hits in time-keepers and percussion (deviations).
    `make_ev(role, pos, acc)` builds a drum event (drums._ev)."""
    p = ctx.params
    rng = ctx.rng
    prob = ONE_OFF_P.get(p.genre, 0.05)
    step = p.bar_beats / (4 * p.bpb)
    for role in ONE_OFF_ROLES:
        part = ctx.parts.get(f"drums.{role}")
        if part is None:
            continue
        for bar, evs in list(part.bars.items()):
            if part.dev[bar] or not evs or not chance(rng, prob):
                continue
            free = [k * step for k in range(4 * p.bpb) if not any(abs(e.pos - k * step) < 1e-6 for e in evs)]
            if free and (len(evs) < 3 or chance(rng, 0.6)):
                part.deviate(bar, "extra", add=[make_ev(role, float(pick(rng, free)), GHOST)])
            elif len(evs) >= 3:
                drop = evs[int(rng.integers(1, len(evs)))]
                part.deviate(bar, "omit", keep=lambda e, d=drop: e is not d)


def mutes(ctx: "Ctx") -> None:
    """Hip-hop / pop: drums (and sometimes the bass) drop out at the end of a phrase."""
    p = ctx.params
    rng = ctx.rng
    prob = {"hiphop": (0.3, 0.12), "pop": (0.1, 0.04)}.get(p.genre)
    if prob is None:
        return
    for sec in ctx.sections:
        if sec.kind not in ("verse", "chorus", "groove", "prechorus") or sec.n_bars < 8:
            continue
        for i in range(7, sec.n_bars, 8):
            bar = sec.start_bar + i
            end = i == sec.n_bars - 1
            if not chance(rng, prob[0] if end else prob[1]):
                continue
            drums = [lid for lid, q in ctx.parts.items() if lid.startswith("drums.") and q.role != "crash" and bar in q.bars]
            if not drums or any(ctx.parts[lid].dev[bar] for lid in drums):
                continue  # a fill is already there
            cut = float(pick(rng, [0.0, p.bar_beats / 2, p.bar_beats - 1], [0.25, 0.45, 0.3]))
            with_bass = chance(rng, 0.5)
            done = []
            for lid, q in ctx.parts.items():
                if (lid in drums or (with_bass and lid.startswith("bass."))) and bar in q.bars \
                        and any(e.pos >= cut - 1e-9 for e in q.bars[bar]):
                    q.deviate(bar, "omit", keep=lambda e, c=cut: e.pos < c - 1e-9)
                    done.append(lid)
            if done:  # record for the tension labels (tension.py labels it as a "beat_cut" device)
                ctx.meta_info.setdefault("mutes", []).append({"bar": int(bar), "pos": cut, "layers": done})


def mini_breaks(ctx: "Ctx") -> None:
    """Club music: one to three layers drop out for the last beats or the last bar of a phrase
    (kick out before the next phrase, hats or bass muted, everything but the drums gone). These
    short holes are the commonest "ear candy" of house / techno / dnb arrangements and keep
    consecutive bars from being copies; every one is an omit deviation."""
    p = ctx.params
    if p.genre not in CLUB:
        return
    rng = ctx.rng
    groups = {"kick": ("drums.kick",), "bass": ("bass.main", "bass.sub"), "hats": ("drums.hat_closed", "drums.hat_open", "drums.ride", "drums.shaker"),
              "perc": ("drums.perc", "drums.rim", "drums.clap"), "music": ("keys.chords", "synth.arp", "keys.piano", "synth.pluck")}
    for sec in ctx.sections:
        if sec.kind not in ("groove", "drop", "intro", "outro") or sec.n_bars < 8:
            continue
        for i in range(3, sec.n_bars, 4):
            end8 = i % 8 == 7
            if i == sec.n_bars - 1 and sec.state == "buildup" or not chance(rng, 0.38 if end8 else 0.14):
                continue
            bar = sec.start_bar + i
            names = [g for g, lids in groups.items() if any(l in ctx.parts and bar in ctx.parts[l].bars for l in lids)]
            if len(names) < 2:
                continue
            k = int(pick(rng, [1, 2, 3], [0.5, 0.35, 0.15]))
            chosen = [names[j] for j in rng.permutation(len(names))[:min(k, len(names) - 1)]]
            cut = float(pick(rng, [0.0, p.bar_beats / 2, p.bar_beats - 1], [0.2, 0.45, 0.35]))
            for g in chosen:
                for lid in groups[g]:
                    q = ctx.parts.get(lid)
                    if q is None or bar not in q.bars or q.dev[bar] or not any(e.pos >= cut - 1e-9 for e in q.bars[bar]):
                        continue
                    q.deviate(bar, "omit", keep=lambda e, c=cut: e.pos < c - 1e-9)


# ── Slow movements ───────────────────────────────────────────────────────────


def velocity_lfos(ctx: "Ctx") -> None:
    """Give time-keepers, percussion and sequences a slow level movement (`info["vel_lfo"]`)."""
    p = ctx.params
    rng = ctx.rng
    prob = 0.75 if p.genre in CLUB else 0.45 if p.feel != "band" else 0.0
    for lid in sorted(ctx.parts):
        part = ctx.parts[lid]
        if part.role in VEL_LFO_ROLES and chance(rng, prob):
            # Periods that are no power of two bars, so the movement never lines up with the loop.
            part.info["vel_lfo"] = {"period_bars": float(pick(rng, [3.0, 5.0, 6.0, 7.0, 10.0, 12.0, 14.0])),
                                    "depth": float(tnormal(rng, 0.16, 0.06, 0.06, 0.3)),
                                    "phase": float(rng.uniform(0, 2 * np.pi))}


def vel_factor(info: dict, bar: int, pos: float, bar_beats: float) -> float:
    """Velocity factor of the part's LFO at a position (1.0 without an LFO)."""
    lfo = info.get("vel_lfo")
    if not lfo:
        return 1.0
    x = (bar + pos / bar_beats) / lfo["period_bars"]
    return float(1.0 + lfo["depth"] * np.sin(2 * np.pi * x + lfo["phase"]))


def filter_rides(ctx: "Ctx") -> None:
    """Club music: slow low-pass openings and dips on bass, chords, piano and sequences."""
    p = ctx.params
    if p.genre not in CLUB:
        return
    rng = ctx.rng
    g = ctx.grid
    for lid in ("bass.main", "keys.chords", "synth.arp", "keys.piano", "synth.pluck"):
        if lid not in ctx.parts or not chance(rng, 0.6):
            continue
        for sec in ctx.sections:
            a, n = sec.start_bar, sec.n_bars
            if sec.kind not in ("groove", "drop", "intro", "outro") or n < 16 or not ctx.on[lid][a:a + n].all():
                continue
            if not chance(rng, 0.7):
                continue
            lo = float(tnormal(rng, 0.5, 0.12, 0.25, 0.75))
            if chance(rng, 0.4) and not sec.drop:
                # Opening: the layer starts dull and opens over 4-16 bars.
                ln = int(min(n, pick(rng, [4, 8, 16])))
                ctx.gradual(lid, "timbre", "cutoff", g.bar_start(a), g.bar_end(a + ln - 1), lo, 1.0)
            else:
                # Dip: closes over 2-8 bars somewhere in the section and opens again.
                down, up = int(pick(rng, [2, 4, 8])), int(pick(rng, [2, 4, 8]))
                if down + up + 4 > n:
                    continue
                s = a + 4 * int(rng.integers(1, (n - down - up) // 4 + 1))
                if not ctx.can_ramp(lid, "cutoff", g.bar_start(s), g.bar_start(s + down + up)):
                    continue  # never close a filter that could not be opened again
                ctx.gradual(lid, "timbre", "cutoff", g.bar_start(s), g.bar_start(s + down), 1.0, lo)
                ctx.gradual(lid, "timbre", "cutoff", g.bar_start(s + down), g.bar_start(s + down + up), lo, 1.0)
