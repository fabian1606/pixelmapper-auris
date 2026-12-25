"""Genre templates: track-level parameters drawn inside each genre's realistic
ranges (domain randomisation inside the template, never free random).

Numbers and their sources are listed in README.md ("Template sources"):
GiantSteps Tempo (Beatport, club genres), Harmonix Set (pop / hip-hop / rock
tempo, length, time signature, section lengths), McGill Billboard (meter,
harmonic rhythm, progressions), de Clercq & Temperley 2011 (rock chord roots),
Beatport / producer guides (EDM key mode, swing), Roger Linn interview (MPC
swing percentages).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gen.compose.rand import chance, mixture, pick, pick_weighted, tnormal

# ── Tempo (BPM of the counted beat; mixture of truncated normals) ───────────
TEMPO = {
    "house": ([(0.75, 124.0, 2.0), (0.25, 124.0, 3.5)], 118.0, 130.0),
    "techno": ([(0.55, 128.0, 4.0), (0.45, 134.0, 5.0)], 120.0, 145.0),
    "dnb": ([(0.75, 174.0, 1.3), (0.25, 170.0, 4.5)], 160.0, 178.0),
    "boombap": ([(0.8, 90.0, 5.0), (0.2, 84.0, 8.0)], 70.0, 100.0),
    "trap": ([(1.0, 145.0, 8.0)], 128.0, 165.0),
    "pop": ([(0.4, 92.0, 8.0), (0.6, 122.0, 8.0)], 68.0, 140.0),
    "band": ([(0.45, 102.0, 14.0), (0.55, 132.0, 18.0)], 70.0, 175.0),
}

# Track length in minutes: (mean, sd, lo, hi).
LENGTH_MIN = {
    "house": (3.9, 0.6, 2.8, 5.0), "techno": (4.2, 0.5, 3.0, 5.0), "dnb": (4.0, 0.6, 2.8, 5.0),
    "hiphop": (3.4, 0.6, 1.8, 4.8), "pop": (3.4, 0.55, 2.0, 4.8), "band": (3.6, 0.7, 1.8, 5.0),
}

# Time signatures: weights (4/4 otherwise).
METER = {"pop": {(4, 4): 0.955, (3, 4): 0.02, (6, 8): 0.025},
         "band": {(4, 4): 0.93, (3, 4): 0.03, (6, 8): 0.04}}

# Mode weights per genre.
MODES = {
    "house": {"minor": 0.6, "dorian": 0.08, "major": 0.32},
    "techno": {"minor": 0.6, "phrygian": 0.2, "dorian": 0.1, "major": 0.1},
    "dnb": {"minor": 0.8, "dorian": 0.05, "major": 0.15},
    "hiphop": {"minor": 0.72, "dorian": 0.08, "major": 0.2},
    "pop": {"major": 0.48, "minor": 0.47, "mixolydian": 0.05},
    "band": {"major": 0.62, "minor": 0.28, "mixolydian": 0.1},
}

# Tonic weights (C..B); band favours guitar keys E A D G C.
TONIC_BAND = [2, 0.6, 2, 0.8, 2.2, 1, 0.7, 2, 0.6, 2.2, 0.7, 1]

# ── Progressions (roman numerals, see theory.py) per genre and mode family ──
PROGS = {
    "house": {
        "minor": {"i7 iv7": 3, "i7 bVII": 2, "i9 bVImaj7": 2, "i7": 1.5, "i bVI bIII bVII": 2, "i7 bVII bVImaj7 bVII": 1,
                  "i7 v7": 1, "ii7 V7": 0.5},
        "major": {"Imaj7 IVmaj7": 3, "ii7 V7": 1.5, "Imaj7 vi7": 1.5, "IVmaj7 V iii7 vi7": 1.5, "I V vi IV": 1, "Imaj7": 1},
    },
    "techno": {
        "minor": {"i": 5, "i7": 2, "i bVII": 1.5, "i bII": 1, "i iv": 1, "i bVI": 1},
        "major": {"I": 3, "Isus2": 1, "I bVII": 1},
    },
    "dnb": {
        "minor": {"i7 bVImaj7": 2.5, "i9 iv9": 1.5, "i bVI bIII bVII": 2, "i bVI": 1.5, "i": 1.5, "i7 bVII bVImaj7 v7": 1},
        "major": {"Imaj7 IVmaj7": 2, "I V vi IV": 1, "vi7 IVmaj7": 1, "Imaj9 iii7": 1},
    },
    "hiphop": {
        "minor": {"i7 iv7": 2.5, "i7 bVImaj7": 2, "i bVI bVII i": 1, "i9": 1.5, "i7 bVII bVImaj7 V7": 1, "i bVI": 2,
                  "i iv": 1.5, "i bVI bIII bVII": 1},
        "major": {"ii7 V7 Imaj7": 1.5, "Imaj7 vi7 ii7 V7": 1.5, "IVmaj7 iii7": 1, "Imaj7 IVmaj7": 1.5},
    },
    "pop": {
        "major": {"I V vi IV": 4, "vi IV I V": 3, "I vi IV V": 2, "IV I V vi": 2, "I IV vi V": 1.5, "I V IV": 1,
                  "I IV": 1, "I bVII IV I": 0.7, "ii IV I V": 0.8, "I V vi iii IV I IV V": 0.5, "I V vi iv": 0.5,
                  "Iadd9 IVadd9": 0.5, "I iii IV V": 0.5},
        "minor": {"i bVI bIII bVII": 3, "i bVII bVI bVII": 2, "i bVI bVII": 2, "i iv bVI bVII": 1.5, "i bIII bVII iv": 1,
                  "i v bVI bVII": 1, "i iv": 0.8},
    },
    "band": {
        "major": {"I IV V IV": 2, "I IV I V": 2, "I V vi IV": 2, "I bVII IV I": 1.5, "I IV": 2, "V IV I": 1,
                  "I vi IV V": 1, "IV V I": 1, "I bVI bVII I": 0.7, "I V IV V": 1,
                  "I7 IV7 I7 V7": 0.6},
        "minor": {"i bVII bVI V": 1.5, "i bVI bIII bVII": 1.5, "i iv v i": 1, "i bVII bVI bVII": 1.5, "i iv": 1,
                  "i bIII bVII iv": 1},
    },
}
# Mode family of the progression tables.
MODE_FAMILY = {"major": "major", "mixolydian": "major", "minor": "minor", "dorian": "minor",
               "phrygian": "minor", "harmonic_minor": "minor"}
PROG_MIXO = {"I bVII IV I": 2, "I bVII": 2, "I bVII IV": 1}
PROG_PHRYG = {"i bII": 3, "i": 2}

# Bars per chord (harmonic rhythm) per genre; 0.5 = two chords per bar.
HARM_RHYTHM = {
    "house": {1: 0.45, 2: 0.45, 4: 0.1}, "techno": {2: 0.3, 4: 0.5, 8: 0.2}, "dnb": {1: 0.3, 2: 0.5, 4: 0.2},
    "hiphop": {1: 0.45, 2: 0.45, 0.5: 0.1}, "pop": {1: 0.65, 0.5: 0.15, 2: 0.2}, "band": {1: 0.55, 0.5: 0.25, 2: 0.2},
}


@dataclass
class TrackParams:
    """Everything sampled once per track."""

    genre: str
    drum_style: str  # pattern library style: house, techno, dnb, boombap, trap, pop, band (+ _34/_68)
    bpm: float
    ts: tuple[int, int]
    bpb: int  # counted beats per bar
    bar_beats: float  # counted beats per bar (= bpb)
    tatum: int  # tatums per counted beat
    tonic: int
    mode: str
    target_s: float
    swing: float  # 16th swing ratio for machine parts (0.5 = straight)
    feel: str  # "machine" | "loose" (hip-hop / pop humanised) | "band" (full human timing)
    live_drums: bool  # True: drums from GMD performances
    progs: dict[str, str] = field(default_factory=dict)  # harmonic group -> progression
    bars_per_chord: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _prog_table(genre: str, mode: str) -> dict[str, float]:
    """Progression weights for the key."""
    if mode == "mixolydian":
        return PROG_MIXO
    if mode == "phrygian":
        return PROG_PHRYG
    fam = MODE_FAMILY[mode]
    return PROGS[genre].get(fam) or PROGS[genre]["minor"]


def sample_params(rng: np.random.Generator, genre: str, force_ts: tuple[int, int] | None = None) -> TrackParams:
    """Draw the track-level parameters of a genre template. `force_ts` forces the time signature
    (scenario controls); the draw it replaces is still made, so nothing else moves."""
    style = genre
    feel = "machine"
    live = False
    swing = 0.5
    if genre == "hiphop":
        style = pick(rng, ["boombap", "trap"], [0.55, 0.45])
        comps, lo, hi = TEMPO[style]
        bpm = mixture(rng, comps, lo, hi)
        feel = "loose" if style == "boombap" else "machine"
        live = style == "boombap" and chance(rng, 0.35)
        swing = tnormal(rng, 0.58, 0.035, 0.5, 0.66) if style == "boombap" else 0.5
    else:
        comps, lo, hi = TEMPO[genre]
        bpm = mixture(rng, comps, lo, hi)
        if genre == "house":
            swing = 0.5 if chance(rng, 0.45) else tnormal(rng, 0.56, 0.025, 0.51, 0.62)
        elif genre in ("techno", "dnb"):
            swing = 0.5 if chance(rng, 0.7) else tnormal(rng, 0.52, 0.015, 0.5, 0.55)
        elif genre == "pop":
            live = chance(rng, 0.4)
            feel = "loose" if live else "machine"
            swing = 0.5 if chance(rng, 0.8) else tnormal(rng, 0.55, 0.02, 0.51, 0.6)
        elif genre == "band":
            live, feel = True, "band"
    ts = (4, 4)
    if genre in METER:
        ts = pick_weighted(rng, METER[genre])
    if force_ts is not None:
        ts = force_ts
    bpb = {(4, 4): 4, (3, 4): 3, (6, 8): 2}[ts]
    tatum = {(4, 4): 4, (3, 4): 4, (6, 8): 6}[ts]
    if ts == (6, 8):
        # Tempo is drawn as the 8th-note rate /3 = dotted-quarter beats; slow 6/8 ballads (~40-65 dotted quarters).
        bpm = tnormal(rng, 52.0, 8.0, 38.0, 72.0)
    elif ts == (3, 4):
        bpm = tnormal(rng, 100.0, 22.0, 70.0, 165.0)
    if ts != (4, 4):
        style = f"{genre}_{ts[0]}{ts[1]}"
    mode = pick_weighted(rng, MODES[genre])
    tonic = int(pick(rng, list(range(12)), TONIC_BAND if genre == "band" else None))
    mean, sd, lo, hi = LENGTH_MIN[genre]
    target_s = 60.0 * tnormal(rng, mean, sd, lo, hi)

    # Progressions per harmonic group (A verse/main, B chorus/hook, C bridge, P prechorus).
    table = _prog_table(genre, mode)
    progs = {}
    for grp in ("A", "B", "C", "P"):
        if grp != "A" and genre in ("house", "techno", "dnb") and chance(rng, 0.6):
            progs[grp] = progs["A"]
        elif grp == "B" and chance(rng, 0.3):
            progs[grp] = progs["A"]
        else:
            progs[grp] = pick_weighted(rng, table)
    hr = HARM_RHYTHM[genre]
    bpc = {}
    for grp, prog in progs.items():
        n = len(prog.split())
        b = float(pick_weighted(rng, hr))
        if n >= 8:
            b = 1.0 if n == 12 else max(0.5, min(b, 1.0))
        if n == 1:
            b = 4.0
        if ts != (4, 4):
            b = max(b, 1.0)
        bpc[grp] = b
    return TrackParams(genre=genre, drum_style=style, bpm=float(bpm), ts=ts, bpb=bpb, bar_beats=float(bpb),
                       tatum=tatum, tonic=tonic, mode=mode, target_s=float(target_s), swing=float(swing),
                       feel=feel, live_drums=live, progs=progs, bars_per_chord=bpc)
