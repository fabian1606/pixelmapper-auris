"""Arrangement forms per genre: the section sequence with lengths in bars,
intended energy and the label state of each section.

Two sources of a form: the rules of this module (`plan_form`: all club genres, and pop / hip-hop /
band on request) and real song skeletons (`skeleton.py`: default for pop / hip-hop / band). Both
end in `finish`, which sets start bars, energies and phrase lengths.

Sources for the lengths (see README.md "Template sources"): Harmonix Set
segment statistics (pop / rock / hip-hop: intro median 4-8 bars, verse 8 or 16,
prechorus 8 or 4, chorus 8 (16 less often), bridge 8), McGill Billboard (same
picture), producer guides for club music (sections in multiples of 8/16 bars,
DJ-friendly 16-32 bar drum intros and outros, build-ups of 4-16 bars).

A `SectionPlan` carries:
  kind    functional class (Score.Section.kind)
  state   label state: "groove" | "breakdown" | "buildup" | "drop"
  drop    True when a drop happens at the section start (after a build-up)
  flags   template switches read by the part generators: "dj" (drum-only
          DJ intro/outro), "filtered" (low-pass filtered intro), "halftime",
          "solo", "ending" (final hit in the last bar), "build_roll" ...;
          real forms add "inst" (no vocals), "quiet" (lower energy), "post"
          (post-chorus)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gen.compose.rand import chance, pick, pick_weighted

# Default energy per kind (jittered per track).
ENERGY = {"intro": 0.35, "verse": 0.55, "prechorus": 0.65, "chorus": 0.85, "bridge": 0.5, "break": 0.3,
          "buildup": 0.7, "drop": 1.0, "groove": 0.72, "outro": 0.35}


@dataclass
class SectionPlan:
    """One planned section (bars are filled in by `layout`)."""

    name: str
    kind: str
    n_bars: int
    state: str = "groove"
    drop: bool = False
    flags: set[str] = field(default_factory=set)
    energy: float = 0.5
    phrase_len: int = 8
    harm: str = "A"  # harmonic group: sections with the same letter share a progression
    start_bar: int = 0


def _s(name: str, kind: str, n: int, state: str = "groove", harm: str = "A", **kw) -> SectionPlan:
    """Shorthand constructor."""
    flags = set(kw.pop("flags", ()))
    return SectionPlan(name=name, kind=kind, n_bars=n, state=state, harm=harm, flags=flags, **kw)


# ── Genre forms ──────────────────────────────────────────────────────────────


def _edm(rng: np.random.Generator, genre: str) -> list[SectionPlan]:
    """House / techno: intro, groove, break, build-up, drop (x1-2), outro."""
    techno = genre == "techno"
    secs = [_s("intro", "intro", pick(rng, [16, 32], [0.45, 0.55]), flags={"dj"})]
    secs.append(_s("groove", "groove", pick(rng, [16, 32], [0.6, 0.4])))
    n_drops = pick(rng, [1, 2], [0.45, 0.55])
    for d in range(n_drops):
        secs.append(_s("break", "break", pick(rng, [8, 16, 32], [0.25, 0.55, 0.2]), state="breakdown", harm="B" if d == 0 and chance(rng, 0.3) else "A"))
        bl = pick(rng, [4, 8, 16], [0.3, 0.55, 0.15] if techno else [0.15, 0.6, 0.25])
        secs.append(_s("buildup", "buildup", bl, state="buildup", flags={"build_roll"} if chance(rng, 0.8) else set()))
        secs.append(_s("drop", "drop", pick(rng, [16, 32], [0.45, 0.55]), drop=True))
        if d == 0 and n_drops == 2 and chance(rng, 0.5):
            secs.append(_s("groove", "groove", pick(rng, [8, 16], [0.4, 0.6])))
    secs.append(_s("outro", "outro", pick(rng, [16, 32], [0.55, 0.45]), flags={"dj"}))
    return secs


def _dnb(rng: np.random.Generator) -> list[SectionPlan]:
    """Drum & bass: long intro, build, drop 32, break, build, drop, outro."""
    secs = [_s("intro", "intro", pick(rng, [16, 32], [0.4, 0.6]), flags={"filtered"} if chance(rng, 0.6) else {"dj"})]
    secs.append(_s("buildup", "buildup", pick(rng, [8, 16], [0.7, 0.3]), state="buildup", flags={"build_roll"}))
    secs.append(_s("drop", "drop", pick(rng, [32, 64], [0.8, 0.2]), drop=True))
    secs.append(_s("break", "break", pick(rng, [16, 32], [0.6, 0.4]), state="breakdown", harm="B" if chance(rng, 0.3) else "A",
                   flags={"halftime"} if chance(rng, 0.3) else set()))
    secs.append(_s("buildup", "buildup", pick(rng, [8, 16], [0.7, 0.3]), state="buildup", flags={"build_roll"}))
    secs.append(_s("drop", "drop", 32, drop=True, flags={"halftime"} if chance(rng, 0.12) else set()))
    secs.append(_s("outro", "outro", pick(rng, [16, 32], [0.5, 0.5]), flags={"dj"}))
    return secs


def _hiphop(rng: np.random.Generator) -> list[SectionPlan]:
    """Hip-hop: intro, (verse 16, hook 8) x 2-3, optional bridge, outro."""
    secs = [_s("intro", "intro", pick(rng, [4, 8], [0.5, 0.5]), harm="A")]
    n_verses = pick(rng, [2, 3], [0.6, 0.4])
    for v in range(n_verses):
        secs.append(_s("verse", "verse", pick(rng, [16, 8, 12, 24], [0.65, 0.15, 0.1, 0.1]), harm="A"))
        secs.append(_s("hook", "chorus", pick(rng, [8, 16], [0.75, 0.25]), harm="B" if chance(rng, 0.4) else "A"))
        if v == 1 and chance(rng, 0.3):
            secs.append(_s("bridge", "bridge", 8, harm="C", state="breakdown" if chance(rng, 0.4) else "groove"))
    secs.append(_s("outro", "outro", pick(rng, [4, 8], [0.5, 0.5]), harm="A", flags={"ending"} if chance(rng, 0.3) else set()))
    return secs


def _pop(rng: np.random.Generator) -> list[SectionPlan]:
    """Pop: intro, verse, pre-chorus, chorus (+ post-chorus drop), bridge, final choruses."""
    edm_pop = chance(rng, 0.2)
    has_pre = chance(rng, 0.7)
    secs = [_s("intro", "intro", pick(rng, [4, 8], [0.45, 0.55]), harm="B" if chance(rng, 0.4) else "A")]
    for v in range(2):
        secs.append(_s("verse", "verse", pick(rng, [8, 16], [0.55, 0.45]), harm="A"))
        if has_pre:
            build = chance(rng, 0.55)
            secs.append(_s("prechorus", "prechorus", pick(rng, [4, 8], [0.35, 0.65]), harm="P",
                           state="buildup" if build else "groove", flags={"build_roll"} if build and chance(rng, 0.6) else set()))
        drop = has_pre and secs[-1].state == "buildup"
        secs.append(_s("chorus", "chorus", pick(rng, [8, 16], [0.7, 0.3]), harm="B", drop=drop))
        if edm_pop:
            secs.append(_s("postchorus", "drop", 8, harm="B", drop=True))  # EDM-pop instrumental drop
    if chance(rng, 0.75):
        brk = chance(rng, 0.35)
        secs.append(_s("bridge", "break" if brk else "bridge", 8, harm="C", state="breakdown" if brk else "groove"))
    if chance(rng, 0.4):
        secs.append(_s("prechorus", "prechorus", 4, harm="P", state="buildup", flags={"build_roll"}))
    secs.append(_s("chorus", "chorus", pick(rng, [8, 16], [0.5, 0.5]), harm="B", drop=secs[-1].state == "buildup"))
    if chance(rng, 0.35):
        secs.append(_s("chorus", "chorus", 8, harm="B"))
    secs.append(_s("outro", "outro", pick(rng, [4, 8], [0.6, 0.4]), harm="B" if chance(rng, 0.5) else "A",
                   flags={"ending"} if chance(rng, 0.5) else set()))
    return secs


def _band(rng: np.random.Generator) -> list[SectionPlan]:
    """Band: intro, verse, (pre), chorus, verse 2, (pre), chorus, bridge / solo, (breakdown),
    double chorus, outro (Harmonix / McGill: verse 8|16, chorus 8, bridge 8, intro 4-8)."""
    has_pre = chance(rng, 0.45)
    pre_len = pick(rng, [4, 8], [0.6, 0.4])
    secs = [_s("intro", "intro", pick(rng, [4, 8], [0.5, 0.5]), harm="A")]
    for _ in range(2):
        secs.append(_s("verse", "verse", pick(rng, [8, 16], [0.55, 0.45]), harm="A"))
        if has_pre:
            secs.append(_s("prechorus", "prechorus", pre_len, harm="P"))
        secs.append(_s("chorus", "chorus", pick(rng, [8, 16], [0.75, 0.25]), harm="B"))
    middle = pick_weighted(rng, {"solo": 0.35, "bridge": 0.3, "bridge_solo": 0.15, "none": 0.2})
    if middle in ("bridge", "bridge_solo"):
        secs.append(_s("bridge", "bridge", 8, harm="C"))
    if middle in ("solo", "bridge_solo"):
        secs.append(_s("solo", "bridge", pick(rng, [8, 16], [0.6, 0.4]), harm=pick(rng, ["A", "B"]), flags={"solo"}))
    if chance(rng, 0.25):
        secs.append(_s("breakdown", "break", pick(rng, [4, 8]), harm="B", state="breakdown"))
    secs.append(_s("chorus", "chorus", 8, harm="B"))
    if chance(rng, 0.65):  # double chorus at the end
        secs.append(_s("chorus", "chorus", 8, harm="B"))
    secs.append(_s("outro", "outro", pick(rng, [4, 8], [0.6, 0.4]), harm="A",
                   flags={"ending"} if chance(rng, 0.6) else set()))
    return secs


# ── Fitting to the target length ─────────────────────────────────────────────


def _fit(rng: np.random.Generator, secs: list[SectionPlan], target_bars: int, genre: str) -> list[SectionPlan]:
    """Shrink / grow section lengths (in musical units) towards `target_bars`.

    Shrinking halves the longest shrinkable section (never below 4 bars, 8 for
    club sections) or removes an optional repeat; growing doubles a short
    groove-like section or repeats a chorus / verse. Stops within half a
    phrase of the target or after 40 steps.
    """
    club = genre in ("house", "techno", "dnb")
    unit = 8 if club else 4
    for _ in range(40):
        total = sum(s.n_bars for s in secs)
        if abs(total - target_bars) <= unit:
            break
        if total > target_bars:
            if not club:
                # Songs drop optional parts first (breakdown, solo, bridge, a repeated final chorus) ...
                opt = [i for i, s in enumerate(secs) if s.kind == "break" or "solo" in s.flags or s.kind == "bridge"
                       or (s.kind == "chorus" and i > 0 and secs[i - 1].kind == "chorus")]
                if opt and total - secs[opt[-1]].n_bars >= target_bars - unit:
                    secs.pop(opt[-1])
                    continue
            # ... then halve long sections (songs: verses / choruses never below 8 bars).
            cands = [s for s in secs if s.n_bars >= 2 * unit and s.n_bars % (2 * unit) == 0 and s.kind not in ("buildup",)
                     and not (club and s.kind in ("intro", "outro") and s.n_bars <= 16)
                     and (club or s.kind in ("intro", "outro", "prechorus") or s.n_bars >= 16)]
            if not cands:
                # Remove a repeatable middle section (a later verse / groove / chorus).
                rem = [i for i, s in enumerate(secs[1:-1], 1) if s.kind in ("groove", "verse", "bridge", "chorus")]
                if not rem or len(secs) <= 4:
                    break
                secs.pop(rem[-1])
                continue
            s = max(cands, key=lambda x: (x.n_bars, x.start_bar))
            s.n_bars //= 2
        else:
            # Grow by doubling a short section (club: 8->16->32; songs: 4->8, 8->16 for verse / chorus)
            # or, when nothing can grow, by inserting one more groove / chorus section.
            if club:
                grow = [s for s in secs if s.kind in ("groove", "drop", "break", "intro", "outro") and s.n_bars in (8, 16)]
            else:
                grow = [s for s in secs if (s.kind in ("intro", "outro") and s.n_bars == 4)
                        or (s.kind in ("verse", "chorus", "bridge") and s.n_bars == 8)]
            grow = [s for s in grow if total + s.n_bars <= target_bars + unit] or grow
            if grow and (total + min(s.n_bars for s in grow) <= target_bars + unit):
                s = pick(rng, grow)
                s.n_bars *= 2
                continue
            if club:
                at = max(i for i, s in enumerate(secs) if s.kind in ("drop", "groove"))
                secs.insert(at + 1, _s("groove", "groove", 16))
            else:
                # Songs: one more verse + chorus after the second chorus (a third verse), once.
                ch = [i for i, s in enumerate(secs) if s.kind == "chorus"]
                if sum(1 for s in secs if s.kind == "verse") >= 3 or len(ch) < 2:
                    break
                at = ch[1]
                secs.insert(at + 1, _s(secs[ch[0]].name, "chorus", 8, harm="B"))  # "hook" in hip-hop
                secs.insert(at + 1, _s("verse", "verse", 16 if genre == "hiphop" else 8, harm="A"))
            if sum(s.n_bars for s in secs) > target_bars + 2 * unit:
                break
    return secs


# Energy offsets of real-form sections (flags set by skeleton.py).
INST_ENERGY = 0.5  # instrumental interlude ("inst": the groove without vocals)


def finish(rng: np.random.Generator, secs: list[SectionPlan], genre: str) -> list[SectionPlan]:
    """Fill in start bars, energies, drop states and phrase lengths of a section list.

    Phrases: 8 bars in club music, 4 elsewhere (8 in half of the long choruses). A section whose
    length is no multiple of the phrase keeps the phrase and ends with a shorter one (9 bars =
    4 + 4 + 1, 7 = 4 + 3: real songs extend or cut the last phrase); sections shorter than a
    phrase are one phrase.
    """
    club = genre in ("house", "techno", "dnb")
    bar = 0
    for idx, s in enumerate(secs):
        s.start_bar = bar
        bar += s.n_bars
        s.energy = float(np.clip(ENERGY[s.kind] + rng.normal(0, 0.04), 0.05, 1.0))
        if genre == "band" and s.kind in ("verse", "chorus"):
            # Dynamics build through the song: later verses / choruses are a bit stronger.
            k = sum(1 for x in secs[:idx] if x.kind == s.kind)
            s.energy = float(min(1.0, s.energy + 0.05 * k))
        # Real-form flags: interludes sit between verse and chorus level, quiet sections lower,
        # post-choruses slightly below their chorus, solos high.
        if s.name == "inst":
            s.energy = float(np.clip(s.energy - ENERGY[s.kind] + INST_ENERGY, 0.05, 1.0))
        if {"solo", "inst"} <= s.flags:  # real-form solos only: rule-based tracks stay as they were
            s.energy = float(min(1.0, s.energy + 0.2))
        if "post" in s.flags:
            s.energy = float(max(0.05, s.energy - 0.05))
        if "quiet" in s.flags:
            s.energy = float(max(0.05, s.energy - 0.2))
        if s.drop:
            s.state = "drop"  # frame labels mark the first DROP_BARS bars as drop (train CONTRACT)
        if club:
            s.phrase_len = 8 if s.n_bars % 8 == 0 else 4 if s.n_bars % 4 == 0 else s.n_bars
        else:
            s.phrase_len = 4 if s.n_bars >= 4 else s.n_bars
            if s.n_bars >= 16 and s.n_bars % 8 == 0 and s.kind == "chorus" and chance(rng, 0.5):
                s.phrase_len = 8
    return secs


def plan_form(rng: np.random.Generator, genre: str, target_bars: int) -> list[SectionPlan]:
    """Rule-based section plan for a genre, fitted to roughly `target_bars` bars."""
    if genre in ("house", "techno"):
        secs = _edm(rng, genre)
    elif genre == "dnb":
        secs = _dnb(rng)
    elif genre == "hiphop":
        secs = _hiphop(rng)
    elif genre == "pop":
        secs = _pop(rng)
    else:
        secs = _band(rng)
    return finish(rng, _fit(rng, secs, target_bars, genre), genre)
