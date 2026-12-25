"""Music theory helpers: keys, scales, chords, roman-numeral progressions,
voicings with voice leading and guitar chord shapes.

Progressions are written as roman numerals relative to the tonic of the key
(`"i bVI bIII bVII"`): an optional accidental (`b`/`#`), the numeral (upper
case = major triad, lower case = minor triad) and an optional suffix
(`7`, `maj7`, `m7`, `9`, `m9`, `sus2`, `sus4`, `add9`, `dim`, `5`, `6`).
Lower-case numerals with suffix `7` give minor sevenths, upper-case `7` gives
dominant sevenths.
"""

from __future__ import annotations

import re

import numpy as np

# ── Pitch classes and scales ─────────────────────────────────────────────────
NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
}

# Semitone offset of each roman numeral (major-scale degrees).
_NUMERAL = {"I": 0, "II": 2, "III": 4, "IV": 5, "V": 7, "VI": 9, "VII": 11}

# Chord qualities: intervals above the root.
QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "5": (0, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
}

# Chord-symbol suffix per quality.
_SUFFIX = {
    "maj": "", "min": "m", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "5": "5",
    "7": "7", "maj7": "maj7", "min7": "m7", "m7b5": "m7b5", "9": "9", "maj9": "maj9", "min9": "m9",
    "add9": "add9", "madd9": "madd9", "6": "6", "min6": "m6",
}

_RN_RE = re.compile(r"^([b#]?)(VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)(.*)$")


def key_name(tonic: int, mode: str) -> str:
    """Human readable key name, e.g. 'A minor'."""
    return f"{NOTE_NAMES[tonic % 12]} {mode}"


def chord_symbol(root: int, quality: str) -> str:
    """Chord symbol such as 'Am7'."""
    return NOTE_NAMES[root % 12] + _SUFFIX[quality]


def parse_numeral(rn: str, tonic: int) -> tuple[int, str]:
    """Roman numeral -> (root pitch class, quality)."""
    m = _RN_RE.match(rn)
    if not m:
        raise ValueError(f"bad numeral {rn!r}")
    acc, num, suf = m.groups()
    root = (tonic + _NUMERAL[num.upper()] + (-1 if acc == "b" else 1 if acc == "#" else 0)) % 12
    minor = num.islower()
    if suf == "":
        q = "min" if minor else "maj"
    elif suf == "7":
        q = "min7" if minor else "7"
    elif suf == "9":
        q = "min9" if minor else "9"
    elif suf == "6":
        q = "min6" if minor else "6"
    elif suf == "add9":
        q = "madd9" if minor else "add9"
    elif suf in ("maj7", "maj9", "sus2", "sus4", "dim", "5", "m7b5", "aug"):
        q = suf
    elif suf in ("m7",):
        q = "min7"
    else:
        raise ValueError(f"bad suffix in {rn!r}")
    return root, q


def chord_pcs(root: int, quality: str) -> list[int]:
    """Pitch classes of a chord (root first)."""
    return [(root + i) % 12 for i in QUALITIES[quality]]


def scale_pcs(tonic: int, mode: str) -> list[int]:
    """Pitch classes of the key's scale."""
    return [(tonic + i) % 12 for i in SCALES[mode]]


def nearest_pitch(pc: int, around: int) -> int:
    """MIDI pitch with pitch class `pc` closest to `around`."""
    base = around - ((around - pc) % 12)
    return base if around - base <= 6 else base + 12


def in_range(pc: int, lo: int, hi: int, prefer: int) -> int:
    """Pitch of class `pc` inside [lo, hi], closest to `prefer`."""
    p = nearest_pitch(pc, prefer)
    while p < lo:
        p += 12
    while p > hi:
        p -= 12
    return p


# ── Voicing with voice leading ───────────────────────────────────────────────


def _candidates(pcs: list[int], lo: int, hi: int, n_voices: int) -> list[list[int]]:
    """Close-position voicings (all inversions, all octaves) inside [lo, hi]."""
    out = []
    tones = list(pcs)
    # Drop the fifth first when the chord has more tones than voices.
    if len(tones) > n_voices and len(tones) >= 4:
        tones = tones[:2] + tones[3:]
    tones = tones[:n_voices]
    if len(tones) < n_voices:  # double the root (an octave up in the stack)
        tones = tones + tones[: n_voices - len(tones)]
    for inv in range(len(tones)):
        order = tones[inv:] + tones[:inv]
        for base in range(lo, hi):
            if base % 12 != order[0]:
                continue
            v = [base]
            for pc in order[1:]:
                p = v[-1] + ((pc - v[-1]) % 12 or 12)
                v.append(p)
            if v[-1] <= hi:
                out.append(v)
    return out


def voice_lead(pcs: list[int], prev: list[int] | None, lo: int, hi: int, n_voices: int,
               rng: np.random.Generator | None = None) -> list[int]:
    """Voicing of `pcs` minimising total voice movement from `prev`.

    Without a previous voicing a candidate near the middle of the range is
    taken (random among the closest few when `rng` is given).
    """
    cands = _candidates(pcs, lo, hi, n_voices)
    if not cands:  # range too small: stack upwards from lo
        return sorted(lo + ((pc - lo) % 12) for pc in pcs[:n_voices])
    if prev is None:
        mid = (lo + hi) / 2
        cands.sort(key=lambda v: abs(np.mean(v) - mid))
        k = 0 if rng is None else int(rng.integers(min(3, len(cands))))
        return cands[k]

    def cost(v: list[int]) -> float:
        a, b = sorted(v), sorted(prev)
        n = min(len(a), len(b))
        return sum(abs(a[i] - b[i]) for i in range(n)) + 3 * abs(len(a) - len(b))

    return min(cands, key=cost)


# ── Guitar chord shapes ──────────────────────────────────────────────────────
STRINGS = (40, 45, 50, 55, 59, 64)  # standard tuning E2 A2 D3 G3 B3 E4

# Barre shapes as fret offsets per string relative to the root fret
# (None = string muted). E-shape: root on the 6th string; A-shape: root on 5th.
_E_SHAPES = {
    "maj": (0, 2, 2, 1, 0, 0), "min": (0, 2, 2, 0, 0, 0), "7": (0, 2, 0, 1, 0, 0),
    "min7": (0, 2, 0, 0, 0, 0), "maj7": (0, None, 1, 1, 0, None), "5": (0, 2, 2, None, None, None),
    "sus4": (0, 2, 2, 2, 0, 0), "sus2": (0, 2, 4, 4, None, None),
}
_A_SHAPES = {
    "maj": (None, 0, 2, 2, 2, 0), "min": (None, 0, 2, 2, 1, 0), "7": (None, 0, 2, 0, 2, 0),
    "min7": (None, 0, 2, 0, 1, 0), "maj7": (None, 0, 2, 1, 2, 0), "5": (None, 0, 2, 2, None, None),
    "sus4": (None, 0, 2, 2, 3, 0), "sus2": (None, 0, 2, 2, 0, 0), "add9": (None, 0, 2, 4, 2, 0),
}
# Fallback quality for shapes we do not have.
_SHAPE_FALLBACK = {"9": "7", "maj9": "maj7", "min9": "min7", "add9": "maj", "madd9": "min",
                   "6": "maj", "min6": "min", "dim": "min", "m7b5": "min7", "aug": "maj"}


def guitar_voicing(root: int, quality: str, prefer_fret: int = 4) -> list[int]:
    """Pitches (low string first) of a barre-chord voicing for the chord.

    Picks between the E-shape and the A-shape, whichever root fret is closer
    to `prefer_fret` (keeps a strummer's hand roughly in place).
    """
    q = quality if quality in _E_SHAPES or quality in _A_SHAPES else _SHAPE_FALLBACK.get(quality, "maj")
    best = None
    for shapes, root_string in ((_E_SHAPES, 0), (_A_SHAPES, 1)):
        if q not in shapes:
            continue
        fret = (root - STRINGS[root_string]) % 12
        if fret == 0 and prefer_fret > 6:
            fret = 12
        d = abs(fret - prefer_fret)
        if best is None or d < best[0]:
            best = (d, shapes[q], fret)
    _, shape, fret = best
    return [STRINGS[i] + fret + off for i, off in enumerate(shape) if off is not None]
