"""Layer rosters per genre: which layers a track can have, how likely each is
to exist, and how likely it is to play in each section kind.

`LayerSpec.probs` maps section kind -> probability that the layer plays in a
section of that kind (sampled once per kind, so all choruses share a layer
set, then lightly mutated per occurrence in `arrange.py`). `dj` is the entry
order in DJ-friendly intros / exit order in outros (None = not part of DJ
staging). `style` lists generator styles with weights (chosen per track).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gen.compose.rand import chance, pick_weighted

KINDS = ("intro", "verse", "prechorus", "chorus", "bridge", "break", "buildup", "drop", "groove", "outro")


@dataclass
class LayerSpec:
    """One possible layer of a genre template."""

    id: str
    role: str
    exist: float  # probability the layer exists in a track
    probs: dict[str, float]
    dj: int | None = None
    style: dict[str, float] = field(default_factory=lambda: {"default": 1.0})
    oneshot: bool = False


def P(base: float = 0.0, **kw: float) -> dict[str, float]:
    """Probability table: `base` for every kind, overridden per kind."""
    d = {k: base for k in KINDS}
    d.update(kw)
    return d


# Shorthands for club music (groove-like kinds) and songs.
def club(g: float, drop: float, intro: float, outro: float, build: float, brk: float) -> dict[str, float]:
    """Club probability table."""
    return P(0.0, groove=g, drop=drop, intro=intro, outro=outro, buildup=build, **{"break": brk})


def song(intro: float, verse: float, pre: float, chorus: float, bridge: float, brk: float, outro: float,
         build: float | None = None, drop: float | None = None) -> dict[str, float]:
    """Song probability table."""
    return P(0.0, intro=intro, verse=verse, prechorus=pre, chorus=chorus, bridge=bridge, outro=outro,
             buildup=pre if build is None else build, drop=chorus if drop is None else drop, groove=verse,
             **{"break": brk})


FX = [
    LayerSpec("fx.riser", "fx_riser", 0.85, P(), oneshot=True),
    LayerSpec("fx.sweep", "fx_noise_sweep", 0.6, P(), oneshot=True),
    LayerSpec("fx.impact", "fx_impact", 0.7, P(), oneshot=True),
    LayerSpec("fx.downlifter", "fx_downlifter", 0.4, P(), oneshot=True),
]
CRASH = LayerSpec("drums.crash", "crash", 0.95, P(), oneshot=True)

ROSTERS: dict[str, list[LayerSpec]] = {
    "house": [
        LayerSpec("drums.kick", "kick", 1.0, club(1, 1, 1, 1, 0.5, 0.03), dj=0),
        LayerSpec("drums.clap", "clap", 0.95, club(0.95, 1, 0.8, 0.8, 0.4, 0.0), dj=2),
        LayerSpec("drums.hat_closed", "hat_closed", 0.9, club(0.9, 1, 0.9, 0.9, 0.6, 0.4), dj=1),
        LayerSpec("drums.hat_open", "hat_open", 0.85, club(0.8, 0.95, 0.6, 0.6, 0.3, 0.0), dj=3),
        LayerSpec("drums.shaker", "shaker", 0.5, club(0.7, 0.9, 0.4, 0.4, 0.5, 0.45), dj=4),
        LayerSpec("drums.perc", "perc", 0.6, club(0.6, 0.85, 0.4, 0.4, 0.3, 0.4), dj=5),
        LayerSpec("drums.ride", "ride", 0.25, club(0.4, 0.85, 0.1, 0.1, 0.2, 0.0), dj=6),
        LayerSpec("drums.snare", "snare", 0.8, P(), style={"roll": 1}),
        CRASH,
        LayerSpec("bass.main", "bass", 0.97, club(1, 1, 0.45, 0.45, 0.5, 0.4), dj=7,
                  style={"offbeat": 3, "syncopated": 3, "follow_kick": 1, "octave": 1.5}),
        LayerSpec("keys.chords", "chords", 0.85, club(0.8, 1, 0.35, 0.35, 0.8, 0.9), dj=8,
                  style={"stab_off": 3, "stab_syn": 3, "pad": 1}),
        LayerSpec("keys.pad", "pad", 0.45, club(0.3, 0.5, 0.4, 0.4, 0.6, 1.0), style={"pad": 1}),
        LayerSpec("keys.piano", "piano", 0.25, club(0.4, 0.5, 0.0, 0.0, 0.5, 0.8), style={"piano_house": 1}),
        LayerSpec("vocal.lead", "vocal", 0.35, club(0.4, 0.8, 0.0, 0.0, 0.5, 0.6), style={"vocal_chop": 1}),
        LayerSpec("synth.lead", "lead", 0.3, club(0.3, 0.9, 0.0, 0.0, 0.4, 0.5), style={"lead_motif": 1}),
        LayerSpec("synth.arp", "arp", 0.3, club(0.6, 0.8, 0.1, 0.1, 0.8, 0.5), style={"arp": 1}),
        *FX,
    ],
    "techno": [
        LayerSpec("drums.kick", "kick", 1.0, club(1, 1, 1, 1, 0.5, 0.0), dj=0),
        LayerSpec("drums.hat_closed", "hat_closed", 0.95, club(0.9, 1, 0.8, 0.8, 0.6, 0.45), dj=1),
        LayerSpec("drums.hat_open", "hat_open", 0.8, club(0.8, 1, 0.5, 0.5, 0.4, 0.1), dj=2),
        LayerSpec("drums.clap", "clap", 0.7, club(0.8, 0.95, 0.5, 0.5, 0.3, 0.0), dj=3),
        LayerSpec("drums.ride", "ride", 0.55, club(0.6, 0.9, 0.2, 0.2, 0.3, 0.1), dj=4),
        LayerSpec("drums.perc", "perc", 0.75, club(0.7, 0.9, 0.5, 0.5, 0.5, 0.5), dj=5),
        LayerSpec("drums.rim", "rim", 0.4, club(0.6, 0.8, 0.3, 0.3, 0.4, 0.3), dj=6),
        LayerSpec("drums.snare", "snare", 0.7, P(), style={"roll": 1}),
        CRASH,
        LayerSpec("bass.main", "bass", 0.95, club(1, 1, 0.45, 0.45, 0.45, 0.3), dj=7,
                  style={"rolling16": 3, "offbeat": 2, "rumble": 2}),
        LayerSpec("synth.arp", "arp", 0.75, club(0.8, 0.9, 0.3, 0.3, 0.9, 0.7), dj=8,
                  style={"seq_one_note": 3, "arp": 1}),
        LayerSpec("keys.chords", "chords", 0.45, club(0.6, 0.9, 0.0, 0.0, 0.7, 0.9), style={"stab_syn": 2, "stab_off": 1}),
        LayerSpec("keys.pad", "pad", 0.5, club(0.3, 0.4, 0.4, 0.4, 0.7, 1.0), style={"pad": 1}),
        LayerSpec("synth.lead", "lead", 0.2, club(0.2, 0.8, 0.0, 0.0, 0.3, 0.5), style={"lead_motif": 1}),
        *FX,
    ],
    "dnb": [
        LayerSpec("drums.kick", "kick", 1.0, club(1, 1, 0.6, 0.8, 0.4, 0.1), dj=0),
        LayerSpec("drums.snare", "snare", 1.0, club(1, 1, 0.6, 0.8, 0.9, 0.1), dj=1, style={"main": 1}),
        LayerSpec("drums.hat_closed", "hat_closed", 0.9, club(0.9, 1, 0.8, 0.8, 0.7, 0.45), dj=2),
        LayerSpec("drums.ride", "ride", 0.45, club(0.5, 0.8, 0.3, 0.3, 0.3, 0.1), dj=3),
        LayerSpec("drums.hat_open", "hat_open", 0.4, club(0.5, 0.8, 0.2, 0.2, 0.2, 0.0), dj=4),
        LayerSpec("drums.shaker", "shaker", 0.35, club(0.6, 0.8, 0.5, 0.5, 0.5, 0.4), dj=5),
        LayerSpec("drums.perc", "perc", 0.3, club(0.5, 0.7, 0.3, 0.3, 0.3, 0.2), dj=6),
        CRASH,
        LayerSpec("bass.main", "bass", 0.95, club(1, 1, 0.3, 0.3, 0.4, 0.35), dj=7, style={"reese": 3, "dnb_sub": 2}),
        LayerSpec("bass.sub", "sub_bass", 0.6, club(1, 1, 0.1, 0.3, 0.2, 0.3), style={"sub_follow": 1}),
        LayerSpec("keys.pad", "pad", 0.75, club(0.6, 0.6, 0.9, 0.6, 0.8, 1.0), style={"pad": 1}),
        LayerSpec("keys.piano", "piano", 0.25, club(0.3, 0.3, 0.6, 0.3, 0.5, 0.8), style={"piano_comp": 1}),
        LayerSpec("synth.lead", "lead", 0.4, club(0.3, 0.8, 0.0, 0.0, 0.3, 0.6), style={"lead_motif": 1}),
        LayerSpec("vocal.lead", "vocal", 0.35, club(0.3, 0.7, 0.3, 0.0, 0.4, 0.6), style={"vocal_chop": 1, "vocal": 1}),
        LayerSpec("synth.arp", "arp", 0.25, club(0.5, 0.6, 0.3, 0.3, 0.7, 0.5), style={"arp": 1}),
        *FX,
    ],
    "hiphop": [
        LayerSpec("drums.kick", "kick", 1.0, song(0.5, 1, 1, 1, 0.7, 0.2, 0.6)),
        LayerSpec("drums.snare", "snare", 0.9, song(0.5, 1, 1, 1, 0.7, 0.2, 0.6)),
        LayerSpec("drums.clap", "clap", 0.5, song(0.3, 0.8, 0.9, 1, 0.6, 0.1, 0.5)),
        LayerSpec("drums.hat_closed", "hat_closed", 1.0, song(0.6, 1, 1, 1, 0.7, 0.3, 0.6)),
        LayerSpec("drums.hat_open", "hat_open", 0.5, song(0.2, 0.6, 0.7, 0.9, 0.4, 0.0, 0.3)),
        LayerSpec("drums.perc", "perc", 0.35, song(0.2, 0.5, 0.5, 0.8, 0.4, 0.1, 0.3)),
        LayerSpec("drums.rim", "rim", 0.3, song(0.3, 0.6, 0.6, 0.6, 0.4, 0.2, 0.3)),
        CRASH,
        LayerSpec("bass.main", "bass", 0.9, song(0.3, 1, 1, 1, 0.6, 0.2, 0.4), style={"follow_kick": 1}),
        LayerSpec("keys.piano", "piano", 0.55, song(0.9, 0.9, 0.9, 1, 0.8, 0.8, 0.9), style={"piano_comp": 1, "pad": 0.5}),
        LayerSpec("keys.chords", "chords", 0.45, song(0.8, 0.8, 0.8, 1, 0.8, 0.8, 0.8), style={"pad": 2, "stab_syn": 1}),
        LayerSpec("synth.pluck", "pluck", 0.45, song(0.6, 0.6, 0.7, 1, 0.5, 0.5, 0.6), style={"hook_pluck": 1}),
        LayerSpec("vocal.lead", "vocal", 0.85, song(0.1, 1, 1, 1, 0.5, 0.3, 0.2), style={"rap": 1}),
        LayerSpec("vocal.hook", "vocal", 0.4, song(0.0, 0.0, 0.0, 1, 0.0, 0.0, 0.0), style={"vocal": 1}),
        *FX[:2],
    ],
    "pop": [
        LayerSpec("drums.kick", "kick", 1.0, song(0.4, 0.95, 1, 1, 0.7, 0.2, 0.6, drop=1)),
        LayerSpec("drums.snare", "snare", 0.85, song(0.3, 0.9, 1, 1, 0.7, 0.1, 0.6)),
        LayerSpec("drums.clap", "clap", 0.45, song(0.2, 0.6, 0.8, 1, 0.5, 0.0, 0.4)),
        LayerSpec("drums.hat_closed", "hat_closed", 0.95, song(0.4, 0.9, 1, 1, 0.6, 0.2, 0.5)),
        LayerSpec("drums.hat_open", "hat_open", 0.4, song(0.1, 0.4, 0.6, 0.9, 0.3, 0.0, 0.3)),
        LayerSpec("drums.shaker", "shaker", 0.35, song(0.4, 0.6, 0.7, 0.9, 0.5, 0.3, 0.4)),
        LayerSpec("drums.tambourine", "tambourine", 0.3, song(0.0, 0.2, 0.5, 1, 0.3, 0.0, 0.3)),
        LayerSpec("drums.ride", "ride", 0.15, song(0.0, 0.0, 0.3, 0.9, 0.3, 0.0, 0.2)),
        CRASH,
        LayerSpec("bass.main", "bass", 0.95, song(0.4, 0.9, 1, 1, 0.7, 0.2, 0.6), style={"root8": 2, "syncopated": 2, "follow_kick": 1}),
        LayerSpec("keys.piano", "piano", 0.6, song(0.9, 0.9, 0.9, 1, 0.9, 1.0, 0.9), style={"piano_comp": 1}),
        LayerSpec("keys.pad", "pad", 0.5, song(0.5, 0.4, 0.7, 0.9, 0.7, 0.8, 0.6), style={"pad": 1}),
        LayerSpec("guitar.strum", "guitar_strum", 0.5, song(0.5, 0.8, 0.9, 1, 0.6, 0.4, 0.6), style={"strum": 1}),
        LayerSpec("synth.arp", "arp", 0.3, song(0.5, 0.3, 0.8, 0.9, 0.5, 0.3, 0.4), style={"arp": 1}),
        LayerSpec("synth.pluck", "pluck", 0.3, song(0.6, 0.3, 0.5, 1, 0.4, 0.3, 0.5), style={"hook_pluck": 1}),
        LayerSpec("vocal.lead", "vocal", 1.0, song(0.0, 1, 1, 1, 0.8, 0.6, 0.3, drop=0.4), style={"vocal": 1}),
        LayerSpec("vocal.double", "vocal", 0.35, song(0.0, 0.0, 0.0, 1, 0.0, 0.0, 0.0), style={"double": 1}),
        *FX[:3],
    ],
    "band": [
        LayerSpec("drums.kick", "kick", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.snare", "snare", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.hat_closed", "hat_closed", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.hat_open", "hat_open", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.ride", "ride", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.tom_low", "tom_low", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.tom_mid", "tom_mid", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.tom_high", "tom_high", 1.0, song(0.7, 1, 1, 1, 0.9, 0.4, 0.8)),
        LayerSpec("drums.tambourine", "tambourine", 0.2, song(0.0, 0.0, 0.3, 0.9, 0.3, 0.0, 0.3)),
        CRASH,
        LayerSpec("bass.main", "bass", 1.0, song(0.6, 1, 1, 1, 0.9, 0.6, 0.8), style={"root8": 3, "follow_kick": 2, "walking": 1}),
        LayerSpec("guitar.strum", "guitar_strum", 0.85, song(0.7, 0.8, 0.9, 1, 0.7, 0.5, 0.8), style={"strum": 1}),
        LayerSpec("guitar.riff", "guitar_riff", 0.7, song(0.6, 0.6, 0.6, 0.9, 0.8, 0.3, 0.6), style={"riff": 2, "power": 1}),
        LayerSpec("keys.piano", "piano", 0.35, song(0.6, 0.6, 0.7, 0.9, 0.7, 0.8, 0.6), style={"piano_comp": 1}),
        LayerSpec("keys.organ", "organ", 0.3, song(0.3, 0.5, 0.7, 0.9, 0.7, 0.5, 0.5), style={"pad": 1}),
        LayerSpec("vocal.lead", "vocal", 0.95, song(0.0, 1, 1, 1, 0.5, 0.5, 0.3), style={"vocal": 1}),
        LayerSpec("vocal.double", "vocal", 0.3, song(0.0, 0.0, 0.0, 1, 0.0, 0.0, 0.0), style={"double": 1}),
    ],
}


def sample_roster(rng: np.random.Generator, genre: str) -> list[tuple[LayerSpec, str]]:
    """Layers that exist in this track with their chosen generator style."""
    out = []
    for spec in ROSTERS[genre]:
        if chance(rng, spec.exist):
            out.append((spec, pick_weighted(rng, spec.style)))
    return out
