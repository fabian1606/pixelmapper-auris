"""Genre keys of the realism benchmark and the mapping of Harmonix genres to them.

Genre keys everywhere: house, techno, dnb, hiphop, pop, band (band = rock / pop
band line-up). Harmonix metadata.csv has 18 genre labels (and a BPM column); the
mapping below assigns each Harmonix track to zero or more keys:

  Dance/Electronic, 60..159 BPM  -> house AND techno (Harmonix has no house/techno
                                    split; both generator genres are compared to the
                                    same four-on-the-floor EDM pool, documented)
  Dance/Electronic, 160..185 BPM -> dnb (only a handful of tracks)
  Dance/Electronic, > 185 BPM    -> excluded (ambiguous double-time annotations)
  Hip-Hop, R&B                   -> hiphop (contemporary R&B is produced on hip-hop beats)
  Pop                            -> pop
  Rock, Alternative, Metal, Classic Rock, Grunge, Prog, Indie Rock, Pop-Rock,
  Punk, Blues, Country           -> band (played by a band line-up)
  Reggaeton, Funk/Disco, World   -> excluded (groove families the generator does not model)
"""

from __future__ import annotations

# ── Keys ─────────────────────────────────────────────────────────────────────

GENRES: tuple[str, ...] = ("house", "techno", "dnb", "hiphop", "pop", "band")

# ── Harmonix mapping ─────────────────────────────────────────────────────────

# Harmonix genre label -> keys (Dance/Electronic is resolved by BPM, see below).
HARMONIX_GENRE_MAP: dict[str, tuple[str, ...]] = {
    "Pop": ("pop",),
    "Hip-Hop": ("hiphop",),
    "R&B": ("hiphop",),
    "Rock": ("band",),
    "Alternative": ("band",),
    "Metal": ("band",),
    "Classic Rock": ("band",),
    "Grunge": ("band",),
    "Prog": ("band",),
    "Indie Rock": ("band",),
    "Pop-Rock": ("band",),
    "Punk": ("band",),
    "Blues": ("band",),
    "Country": ("band",),
    # Excluded on purpose (no generator genre with that groove family):
    "Reggaeton": (),
    "Funk/Disco": (),
    "World": (),
}

DNB_BPM = (160.0, 185.0)  # Dance/Electronic tempo range mapped to dnb


def harmonix_keys(genre: str, bpm: float | None) -> tuple[str, ...]:
    """Genre keys of one Harmonix track (empty tuple = excluded)."""
    if genre == "Dance/Electronic":
        if bpm is None:
            return ("house", "techno")
        if DNB_BPM[0] <= bpm <= DNB_BPM[1]:
            return ("dnb",)
        if bpm > DNB_BPM[1]:
            return ()
        return ("house", "techno")
    return HARMONIX_GENRE_MAP.get(genre, ())


def parse_genres(arg: str) -> list[str]:
    """CLI helper: "all" or a comma list of keys -> validated list."""
    if arg in ("all", "", None):
        return list(GENRES)
    out = [g.strip() for g in arg.split(",") if g.strip()]
    bad = [g for g in out if g not in GENRES]
    if bad:
        raise ValueError(f"unknown genre keys {bad}; valid: {GENRES}")
    return out


def genre_from_track_id(track_id: str) -> str | None:
    """Generator track ids are "<genre>_<seed>": returns the genre prefix if valid."""
    head = track_id.split("_", 1)[0]
    return head if head in GENRES else None
