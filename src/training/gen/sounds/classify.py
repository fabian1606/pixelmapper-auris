"""Drum role classification from file names, plus an audio sanity check.

`role_from_name(path)` maps a sample path to one of the drum roles of
`gen.score.DRUM_ROLES` using keyword rules on its path tokens (None when no
rule matches). `sanity_reject(role, prepared)` returns a reason string when
the audio features contradict the role (e.g. a "kick" with a 6 kHz spectral
centroid), else None. The rules are deliberately lenient: they only drop
obviously misclassified / broken files.
"""

from __future__ import annotations

import re

from gen.sounds.prep import Prepared

# ── Name rules ──────────────────────────────────────────────────────────────

# Ordered (role, regex) rules applied to the lower-cased file name first and
# the parent directories second. Regexes see space-separated tokens.
_RULES: list[tuple[str, str]] = [
    ("hat_open", r"(open|opn)_?(hi_?)?_?(hat|hh)|(hi_?hat|hat|hh)_?(open|opn|op)\b|\b(oh|ohh|hho|hhopen|ohat)\b|hh_?o\b"),
    ("hat_closed", r"(closed|clsd|cl|pedal|ped)_?(hi_?)?_?(hat|hh)|(hi_?hat|hat|hh)_?(closed|clsd|cl|pedal|ped|tip|shank|ch)\b|\b(ch|chh|hhc|cht|hhclosed|phh)\b|hh_?c\b"),
    ("hat_closed", r"hi_?hat|\bhats?\b|\bhh\b|hihat"),
    ("tambourine", r"tamb"),
    ("shaker", r"shak|maraca|cabasa|caxixi"),
    ("ride", r"ride|\brd\b|\bcy_?rd"),
    ("crash", r"crash|china|splash|\bcr\b|cymbal|\bcym\b"),
    # "rimshot" / "RS" is an accented snare hit; rim click / side stick is "rim".
    ("tom_mid", r"\btt\b"),
    ("snare", r"\brim_?shot|\brs\b"),
    ("rim", r"\brim|side_?stick|cross_?stick|\bstick\b"),
    ("clap", r"clap|\bcp\b|\bhc\b|snap"),
    ("tom_low", r"(floor|low|lo|fl)_?tom|tom_?(floor|low|lo|fl|3|4)\b|\blt\b|\bft\b"),
    ("tom_mid", r"(mid|md)_?tom|tom_?(mid|md|2)\b|\bmt\b"),
    ("tom_high", r"(high|hi|rack)_?tom|tom_?(high|hi|rack|1)\b|\bht\b"),
    ("tom_mid", r"\btoms?\b"),
    ("kick", r"kick|bass_?drum|\bbd\b|\bkik\b|\bbassdrum\b|\bkck\b"),
    ("snare", r"snare|\bsd\b|\bsnr\b|\bsn\b"),
    ("perc", r"cowbell|conga|bongo|clave|wood_?block|timbal|agogo|guiro|triangle|\bperc\b|percussion|\bcb\b|\bcl\b|\bblock\b|tabla|djembe|cajon|claves"),
]
# "_?" in the rules means "optional space" between tokens.
_COMPILED = [(role, re.compile(rx.replace("_?", " ?"))) for role, rx in _RULES]


def _tokens(text: str) -> str:
    """Normalise to space-separated lower-case alnum tokens (digits split off)."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # camelCase -> camel Case
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    text = re.sub(r"(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", " ", text)
    return " ".join(text.split())


def _match(text: str) -> str | None:
    """Role of the first rule matching the token string of `text`."""
    t = _tokens(text)
    for role, rx in _COMPILED:
        if rx.search(t):
            return role
    return None


def role_from_name(path: str, depth: int = 2) -> str | None:
    """Drum role of a sample path: file name first, then up to `depth` parent dirs."""
    parts = path.replace("\\", "/").split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    role = _match(stem)
    if role:
        return role
    for d in reversed(parts[-1 - depth : -1]):
        role = _match(d)
        if role:
            return role
    return None


# ── Audio sanity check ──────────────────────────────────────────────────────

_BRIGHT = {"hat_closed", "hat_open", "shaker", "tambourine", "ride", "crash"}


def sanity_reject(role: str, p: Prepared) -> str | None:
    """Reason why `p` does not fit `role` (None = keep)."""
    dur = len(p.audio) / p.sr
    if p.peak_db < -60:
        return "too quiet"
    if dur < 0.03:
        return "too short"
    if role == "kick" and (p.centroid_hz > 4000 or p.low_ratio < 0.02):
        return f"kick too bright (centroid {p.centroid_hz:.0f} Hz, low {p.low_ratio:.2f})"
    # Soft cymbal hits are darker than soft hats: lower floor for crash / ride.
    floor = 1000 if role in ("crash", "ride") else 1500
    if role in _BRIGHT and (p.centroid_hz < floor or p.low_ratio > 0.6):
        return f"{role} too dark (centroid {p.centroid_hz:.0f} Hz, low {p.low_ratio:.2f})"
    if role in ("snare", "clap") and p.centroid_hz < 250:
        return f"{role} too dark (centroid {p.centroid_hz:.0f} Hz)"
    if role in ("hat_closed",) and dur > 3.0 and p.decay_s > 1.5:
        return "closed hat rings like an open hat"
    return None
