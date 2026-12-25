"""Real song forms: draw the skeleton of a Harmonix song and turn it into a section plan.

`form_extract.py` writes data/gen/forms/skeletons.json: one skeleton per Harmonix
**training** song (ordered sections with their length in bars, meter, tempo, duration). For pop,
hip-hop and band tracks the composer draws one skeleton that fits the template (genre bucket, meter,
drum style, tempo window) and takes the form, the tempo and therefore the length from that one song,
so the real correlation between form, tempo and length survives. The music that fills the form is
the generator's own.

Split safety: the loader refuses a library that contains an id of heldout.json (Harmonix val + test,
the songs the transfer probe evaluates on); `test_skeleton.py` checks the same against splits.json.

Mapping of the Harmonix function `fn` to the generator's section kinds (LABELS.md kinds only):
    intro       intro; an "intro" in the middle of a song is an instrumental interlude (-> inst)
    verse       verse (harmonic group A)
    prechorus   prechorus (group P); pop: 55 % are build-ups (state buildup, the chorus then drops)
    chorus      chorus (group B; named "hook" in hip-hop)
    postchorus  kind chorus, name "postchorus"; pop "EDM-pop" tracks (50 % of the tracks whose
                skeleton has one): kind drop with a drop at its start
    bridge      bridge (group C); pop 35 % / hip-hop 40 %: a breakdown
    solo        kind bridge, flags solo + inst (no vocal), group A or B
    inst        kind groove, name "inst", flag inst: the verse groove without vocals (group A);
                as the last section of a song it is the outro
    break       kind break, state breakdown
    build       kind buildup with a roll, the next section drops (a last section becomes the outro)
    outro       outro; an "outro" that is not at the end is an interlude (-> inst)
    other       like inst
Flags from the label: `inst` (instrumental verse / chorus: vocals rest), `quiet` (lower energy).
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from typing import Any

import numpy as np

from gen.compose.form import SectionPlan, _s
from gen.compose.rand import chance, pick, tnormal
from gen.compose.templates import TrackParams

# data/gen/forms relative to this file (src/training/gen/compose).
FORMS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                                         "data", "gen", "forms"))
REBUILD = "$PY -I src/training/gen/compose/form_extract.py"

SKELETON_GENRES = ("pop", "hiphop", "band")  # genres that use real forms by default
MIN_POOL = 5  # fewer matching skeletons than this -> rule-based form (too little variety)

# Tempo windows (counted-beat BPM) in which a skeleton may serve a drum style. The 4/4 windows are
# the template ranges of templates.TEMPO, widened where real songs exist (pop 68-140 -> 62-165, band
# 70-175 -> 62-175, boom bap 70-100 -> 68-112); 3/4 and 6/8 are the template ranges.
TEMPO_WINDOW = {"pop": (62.0, 165.0), "band": (62.0, 175.0), "boombap": (68.0, 112.0), "trap": (128.0, 165.0),
                (3, 4): (70.0, 165.0), (6, 8): (38.0, 72.0)}
# Trap is counted at its double-time tempo (LABELS.md): a hip-hop song annotated at 64-82.5 BPM
# serves trap with every bar split in two (tempo x 2, bars x 2, same length in seconds).
TEMPO_JITTER_SD, TEMPO_JITTER_MAX = 0.02, 0.05  # relative tempo jitter (log-normal sd, hard limit)
MIN_S, MAX_S = 90.0, 300.0  # music span of a track after the jitter (generator: 1.5-5 min)

_warned = False


# ── Library ──────────────────────────────────────────────────────────────────


def available() -> bool:
    """True when the extracted skeleton library exists."""
    return os.path.exists(os.path.join(FORMS_DIR, "skeletons.json"))


@lru_cache(maxsize=1)
def library() -> tuple[dict[str, Any], ...]:
    """All usable skeletons, sorted by id (deterministic draws). Raises when the library contains a
    held-out (val / test) Harmonix id."""
    with open(os.path.join(FORMS_DIR, "skeletons.json")) as fh:
        data = json.load(fh)
    held_path = os.path.join(FORMS_DIR, "heldout.json")
    if not os.path.exists(held_path):
        raise RuntimeError(f"{held_path} is missing: cannot prove the skeletons are train-split only; rebuild: {REBUILD}")
    with open(held_path) as fh:
        heldout = set(json.load(fh)["ids"])
    leaked = sorted(s["id"] for s in data["skeletons"] if s["id"] in heldout)
    if leaked:
        raise RuntimeError(f"skeleton library contains held-out Harmonix tracks {leaked[:5]}; rebuild: {REBUILD}")
    return tuple(sorted((s for s in data["skeletons"] if s.get("usable", True)), key=lambda s: s["id"]))


def _variants(sk: dict[str, Any], style: str, ts: tuple[int, int]) -> list[tuple[float, int]]:
    """(tempo, bar multiplier) under which a skeleton fits the drum style's tempo window."""
    lo, hi = TEMPO_WINDOW[ts] if ts != (4, 4) else TEMPO_WINDOW[style]
    out = []
    if lo <= sk["bpm"] <= hi:
        out.append((sk["bpm"], 1))
    if style == "trap" and lo <= 2 * sk["bpm"] <= hi:
        out.append((2 * sk["bpm"], 2))
    return out


@lru_cache(maxsize=32)
def pool(genre: str, style: str, ts: tuple[int, int]) -> tuple[tuple[dict[str, Any], float, int], ...]:
    """Skeletons a track may draw: (skeleton, tempo, bar multiplier). 4/4: the genre's own bucket;
    3/4 and 6/8 are rare, so pop and band share their songs of that meter."""
    buckets = (genre,) if ts == (4, 4) else ("pop", "band")
    key = style if style in TEMPO_WINDOW else genre  # pop_34 / band_68 ... use the meter window
    out = []
    for sk in library():
        if sk["bucket"] in buckets and tuple(sk["ts"]) == ts:
            out += [(sk, bpm, mult) for bpm, mult in _variants(sk, key, ts)]
    return tuple(out)


def draw(rng: np.random.Generator, params: TrackParams) -> dict[str, Any] | None:
    """Draw a skeleton for the template parameters; None when too few fit (rule-based form then).

    Returns {"skeleton", "bpm", "mult", "jitter"}: `bpm` is the song's tempo times the jitter,
    limited so that the tempo stays inside the style's window and the music span inside 1.5-5 min.
    """
    cands = pool(params.genre, params.drum_style, tuple(params.ts))
    if len(cands) < MIN_POOL:
        return None
    sk, bpm, mult = cands[int(rng.integers(len(cands)))]
    jitter = float(np.exp(tnormal(rng, 0.0, TEMPO_JITTER_SD, -TEMPO_JITTER_MAX, TEMPO_JITTER_MAX)))
    lo, hi = TEMPO_WINDOW[tuple(params.ts)] if tuple(params.ts) != (4, 4) else \
        TEMPO_WINDOW[params.drum_style if params.drum_style in TEMPO_WINDOW else params.genre]
    # Length limits: span = bars * beats per bar * 60 / tempo.
    beats = sk["bars"] * mult * params.bpb
    lo, hi = max(lo, beats * 60.0 / MAX_S), min(hi, beats * 60.0 / MIN_S)
    new = float(np.clip(bpm * jitter, lo, hi))
    return {"skeleton": sk, "bpm": new, "mult": mult, "jitter": new / bpm}


# ── Skeleton -> section plan ─────────────────────────────────────────────────


def to_sections(rng: np.random.Generator, genre: str, sk: dict[str, Any], mult: int = 1) -> list[SectionPlan]:
    """Section plan (kinds, states, flags, harmonic groups) of a skeleton for a genre."""
    src = sk["sections"]
    n = len(src)
    # The leading run of intros and the trailing run of outros keep their function; elsewhere they
    # are interludes.
    lead = 0
    while lead < n and src[lead]["fn"] == "intro":
        lead += 1
    tail = n
    while tail > 0 and src[tail - 1]["fn"] == "outro":
        tail -= 1
    # Track-level choices (drawn once so that repeated sections agree).
    intro_harm = "B" if genre == "pop" and chance(rng, 0.4) else "A"
    outro_harm = "B" if genre == "pop" and chance(rng, 0.5) else "A"
    hook_harm = "B" if genre != "hiphop" or chance(rng, 0.4) else "A"
    solo_harm = pick(rng, ["A", "B"])
    post_drop = genre == "pop" and chance(rng, 0.5)
    chorus_name = "hook" if genre == "hiphop" else "chorus"

    # Resolved functions (interludes) and which sections can take a drop after a build-up.
    fns = []
    for i, x in enumerate(src):
        fn = x["fn"]
        if (fn == "intro" and i >= lead) or (fn == "outro" and i < tail) or fn == "other":
            fn = "inst"
        fns.append(fn)
    if fns[-1] == "inst":  # an instrumental last section is the outro, whatever its label says
        fns[-1] = "outro"
    can_drop = [fn in ("chorus", "postchorus", "verse", "inst", "solo") for fn in fns] + [False]
    for i, fn in enumerate(fns):
        if fn == "build" and not can_drop[i + 1]:
            fns[i] = "outro" if i == n - 1 else "prechorus"

    secs: list[SectionPlan] = []
    for i, x in enumerate(src):
        fn, bars, flags = fns[i], int(x["bars"]) * mult, set(x.get("flags", ()))
        drop = bool(secs) and secs[-1].state == "buildup"
        if fn == "intro":
            sec = _s("intro", "intro", bars, harm=intro_harm)
        elif fn == "verse":
            sec = _s("verse", "verse", bars, harm="A", drop=drop)
        elif fn == "prechorus":
            build = genre == "pop" and can_drop[i + 1] and chance(rng, 0.55)
            sec = _s("prechorus", "prechorus", bars, harm="P", state="buildup" if build else "groove",
                     flags={"build_roll"} if build and chance(rng, 0.6) else set())
        elif fn == "chorus":
            sec = _s(chorus_name, "chorus", bars, harm=hook_harm, drop=drop)
        elif fn == "postchorus":
            if post_drop:
                sec = _s("postchorus", "drop", bars, harm=hook_harm, drop=True)  # EDM-pop instrumental drop
            else:
                sec = _s("postchorus", "chorus", bars, harm=hook_harm, drop=drop, flags={"post"})
        elif fn == "bridge":
            brk = (genre == "pop" and chance(rng, 0.35)) or (genre == "hiphop" and chance(rng, 0.4))
            if brk and genre == "pop":
                sec = _s("bridge", "break", bars, harm="C", state="breakdown")
            else:
                sec = _s("bridge", "bridge", bars, harm="C", state="breakdown" if brk else "groove")
        elif fn == "solo":
            sec = _s("solo", "bridge", bars, harm=solo_harm, flags={"solo", "inst"}, drop=drop)
        elif fn == "break":
            sec = _s("breakdown", "break", bars, harm="B" if genre == "band" else "A", state="breakdown")
        elif fn == "build":
            sec = _s("buildup", "buildup", bars, harm="P", state="buildup", flags={"build_roll"})
        elif fn == "outro":
            sec = _s("outro", "outro", bars, harm=outro_harm)
        else:  # inst
            sec = _s("inst", "groove", bars, harm="A", flags={"inst"}, drop=drop)
        sec.flags |= flags & {"inst", "quiet"}
        secs.append(sec)
    # Final hit (the last section may be a chorus: 38 % of the pop skeletons end on one).
    if chance(rng, {"pop": 0.5, "hiphop": 0.3, "band": 0.6}.get(genre, 0.4)):
        secs[-1].flags.add("ending")
    return secs


def describe(sk: dict[str, Any]) -> str:
    """One-line text form of a skeleton: 'intro4 verse8 chorus8 ...'."""
    return " ".join(f"{x['fn']}{x['bars']}" for x in sk["sections"])


def warn_missing() -> None:
    """One warning per process when the library is missing and the rules are used instead."""
    global _warned
    if not _warned:
        _warned = True
        print(f"[compose] {FORMS_DIR}/skeletons.json missing: rule-based forms are used (rebuild: {REBUILD})",
              file=sys.stderr)
