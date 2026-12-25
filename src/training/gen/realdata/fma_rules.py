"""Selection rules for the FMA reference set: genre buckets, tiers and licences.

FMA genre ids come from fma_metadata/genres.csv. Genres are chosen by the
artist (label noise!), so the selection prefers tracks whose *whole* genre list
fits the bucket (tier 0) and only falls back to looser tiers to reach the target.

Tiers (lower = cleaner):
  0  every genre of the track is a bucket genre or a neutral parent
  1  additionally only "near" genres (stylistic neighbours, still the same groove family)
  2  anything else, except hard-excluded genres
  -  excluded: a genre of another bucket (ambiguous) or a hard-excluded genre
"""

from __future__ import annotations

import re

# ── Genre buckets ────────────────────────────────────────────────────────────

# Core genres: the track must carry at least one of them.
BUCKET_GENRES: dict[str, set[int]] = {
    "house": {182},  # House
    "techno": {181},  # Techno
    "dnb": {337, 695},  # Drum & Bass, Jungle
    "hiphop": {21, 539, 100, 811},  # Hip-Hop, Rap, Alternative Hip-Hop, Hip-Hop Beats
    "pop": {10, 362},  # Pop, Synth Pop
    "band": {12, 66, 111, 85},  # Rock, Indie-Rock, Power-Pop, Garage (rock)
}

# Neutral parents: carry no extra style information (tier 0 allowed).
NEUTRAL_GENRES: dict[str, set[int]] = {
    "house": {15, 296},  # Electronic, Dance
    "techno": {15, 296},
    "dnb": {15},
    "hiphop": set(),
    "pop": set(),
    "band": set(),
}

# Near genres: stylistic neighbours that keep the bucket's groove family (tier 1).
# Ids verified against fma_metadata/genres.csv.
NEAR_GENRES: dict[str, set[int]] = {
    "house": {11, 14, 19, 377, 184},  # Disco, Soul-RnB, Funk, Deep Funk, Minimal Electronic
    "techno": {184, 70},  # Minimal Electronic, Industrial
    "dnb": {542, 468},  # Breakbeat, Dubstep
    "hiphop": {15, 14, 19, 1235},  # Electronic, Soul-RnB, Funk, Instrumental
    "pop": {15, 296, 14, 11},  # Electronic, Dance, Soul-RnB, Disco
    "band": {25, 89, 58, 88, 45, 36, 98},  # Punk, Post-Punk, Psych-Rock, New Wave, Loud-Rock, Krautrock, Progressive
}

# Hard exclusions: styles whose rhythm/arrangement would bias the pattern statistics
# (beatless / noise / collage, IDM / breakcore / glitch, chiptune, metal, acoustic
# folk / jazz / classical families, spoken word, lo-fi, experimental pop).
EXCLUDED_GENRES: set[int] = {
    # Experimental (38) family + other non-song material
    1, 6, 7, 16, 20, 22, 30, 32, 38, 41, 47, 107, 125, 138, 186, 188, 224, 247, 250, 267, 360, 374, 378, 456, 514,
    # electronic sub-styles with irregular / programmed-glitch rhythm or no beat
    42, 183, 185, 236, 240, 297,
    # noise-rock / metal family
    53, 90, 31, 101, 167, 361, 439,
    # classical / folk / jazz / blues / country / old-time families
    5, 187, 322, 441, 442, 443, 444, 659,
    17, 33, 49, 94, 103, 180,
    4, 37, 74, 97, 178, 179, 810, 906,
    3, 8, 9, 63, 137, 651,
    # lo-fi, experimental pop, soundtrack, easy listening
    27, 76, 18, 13,
}

# ── Licences ─────────────────────────────────────────────────────────────────

# Allowed licence URLs (checked live 2026-12-19, see README): CC BY, BY-SA, BY-NC,
# BY-NC-SA (any version / port), CC0, Public Domain Mark, legacy CC public domain.
# Everything with "nd" (NoDerivatives), FMA's own licences, sampling+, Art Libre etc. is excluded.
_ALLOWED_LICENCE = re.compile(
    r"^https?://creativecommons\.org/("
    r"licenses/(by|by-sa|by-nc|by-nc-sa)/[0-9.]+(/[a-z-]+)?/?"
    r"|publicdomain/(zero|mark)/1\.0/?"
    r"|licenses/publicdomain/?"
    r")$"
)


def licence_allowed(url: str) -> bool:
    """True when the licence URL is a clearly CC non-ND licence or public domain."""
    return bool(_ALLOWED_LICENCE.match(str(url).strip()))


def licence_family(url: str) -> str:
    """Short family key for reporting (by, by-sa, by-nc, by-nc-sa, cc0, pdm, pd)."""
    u = str(url)
    if "publicdomain/zero" in u:
        return "cc0"
    if "publicdomain/mark" in u:
        return "pdm"
    if "licenses/publicdomain" in u:
        return "pd"
    m = re.search(r"/licenses/([a-z-]+)/", u)
    return m.group(1) if m else "other"


# ── Tiering ──────────────────────────────────────────────────────────────────


def bucket_tier(bucket: str, genres: set[int]) -> int | None:
    """Tier of a track (genre id set) for a bucket, or None when not eligible."""
    core = BUCKET_GENRES[bucket]
    if not genres & core:
        return None
    others = set().union(*(g for b, g in BUCKET_GENRES.items() if b != bucket))
    if genres & others:  # claimed by two buckets: ambiguous, skip
        return None
    if genres & EXCLUDED_GENRES:
        return None
    rest = genres - core - NEUTRAL_GENRES[bucket]
    if not rest:
        return 0
    if rest <= NEAR_GENRES[bucket]:
        return 1
    return 2
