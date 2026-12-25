"""Helpers shared by pack modules: note names, velocity tags, ids, file walks."""

from __future__ import annotations

import os
import re

# ── Note names ──────────────────────────────────────────────────────────────

_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
# Note token: letter, optional accidental (#, s, b), octave (may be -1).
_NOTE_RX = re.compile(r"(?<![A-Za-z])([A-G])(#|s|b)?(-?\d)(?!\d)")
_NOTE_RX_LOWER = re.compile(r"(?<![A-Za-z])([a-g])(#|s|b)?(-?\d)(?!\d)")


def note_to_midi(letter: str, acc: str | None, octave: int) -> int:
    """MIDI number with C4 = 60 (scientific pitch notation)."""
    pc = _PC[letter.lower()] + (1 if acc in ("#", "s") else -1 if acc == "b" else 0)
    return 12 * (octave + 1) + pc


def find_note(name: str) -> int | None:
    """Last note token in `name` (e.g. "Piano_A#3_vl2" -> 58), else None.

    The octave convention of the source is not trusted: packs verify roots
    with a pitch estimate and correct a whole-octave offset per instrument.
    """
    # Upper-case note letters first: "f1" in "Harp_A2_f1" is a dynamic marking.
    hits = list(_NOTE_RX.finditer(name)) or list(_NOTE_RX_LOWER.finditer(name))
    if not hits:
        return None
    m = hits[-1]
    return note_to_midi(m.group(1), m.group(2), int(m.group(3)))


# ── Velocity / round robin tags ─────────────────────────────────────────────

_DYN = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"]


def find_int_tag(name: str, prefixes: tuple[str, ...]) -> int | None:
    """Integer after one of `prefixes` as its own token (e.g. "vl3", "rr2")."""
    for p in prefixes:
        m = re.search(rf"(?:^|[_\-\s.]){p}(\d+)(?=$|[_\-\s.])", name, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def find_dynamic(name: str) -> int | None:
    """Rank of a dynamic marking token (ppp=0 .. fff=7), else None."""
    for tok in re.split(r"[_\-\s.]+", name.lower()):
        tok = tok.rstrip("0123456789")
        if tok in _DYN:
            return _DYN.index(tok)
    for word, rank in (("soft", 2), ("quiet", 2), ("med", 4), ("medium", 4), ("loud", 6), ("hard", 6)):
        if re.search(rf"(?:^|[_\-\s]){word}(?:$|[_\-\s\d])", name.lower()):
            return rank
    return None


def dense_layers(values: list[int]) -> dict[int, int]:
    """Map raw velocity values to dense layer indices 0..n-1 (sorted)."""
    return {v: i for i, v in enumerate(sorted(set(values)))}


# ── Misc ────────────────────────────────────────────────────────────────────


def slug(text: str) -> str:
    """Lower-case id fragment (alnum and "-" only)."""
    text = text.replace("#", "s")
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def walk_audio(root: str, exts: tuple[str, ...] = (".wav", ".flac", ".aif", ".aiff", ".ogg")) -> list[str]:
    """Sorted audio files below `root` (skips macOS resource forks)."""
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d != "__MACOSX")
        for f in fn:
            if f.lower().endswith(exts) and not f.startswith("._"):
                out.append(os.path.join(dp, f))
    return sorted(out)
