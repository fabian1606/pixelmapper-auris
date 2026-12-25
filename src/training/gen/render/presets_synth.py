"""Presets for pitched synth / keys roles: `make_synth_preset(role, style, rng)`.

Roles: bass, sub_bass, pad, chords, piano, organ, pluck, arp, lead. Returns
{"engine", "name", "params"} (optionally "fallback" for sampler presets);
`presets.make_preset` adds role, style and the per-layer fx.

Sound families per role (weights depend on the style, see the builders)
- bass      subtractive: analog saw/square/pulse/tri (pluck or sustained,
            mono with glide 0-60 ms or poly), acid 303 (techno), reese (dnb),
            808 (hiphop, sine glide), synth finger bass (band); FM bass;
            real bass multisamples (sampler, synth fallback) with p per style
            (BASS_SAMPLE: band 0.9, pop 0.65, hiphop/house 0.5, techno/dnb 0.45;
            the finger-bass stand-in is replaced by a real bass with p 0.97)
- sub_bass  sine (+0-30 % triangle), drive 0-0.3, LP 150-400 Hz, mono, glide in hiphop
- pad       supersaw (5/7/9 saws, detune 0.1-0.35 st), PWM (depth 0.1-0.35,
            rate 0.2-1.5 Hz), warm detuned saws, glass (triangles + sine);
            attack 0.08-1.5 s, release 0.4-2.5 s, LP 600-4000 Hz, filter LFO 0-0.6 oct
- chords    style-dependent mix of stabs (house saw/square, techno dub stab,
            dnb reese / poly), pads, FM e-piano (rhodes, wurli, dx ep), organ, piano
- piano     modal piano (grand / upright / bright / felt / honky-tonk), wrapped
            as sampler preset with real piano samples with p = 0.95 (e-piano 0.85,
            organ 0.4; pads: sampled string sections with PAD_STRINGS_P)
- organ     tonewheel: 12 classic registrations +-1 drawbar step, percussion
            (2nd/3rd, 0.15-1.0 s), click 0.05-0.8, drive 0-0.6, rotary slow/fast
            (mix 0.7-1.0) or a dry clicky "house organ"; sampled organ p = 0.4
- pluck/arp saw/square/pulse/supersaw/tri, LP 250-1500 Hz (arp x1-2) with
            2-5 oct filter env decaying 0.04-0.5 s, amp decay 0.1-0.9 s (arp <= 0.35 s);
            FM pluck / FM bell (hiphop and pop more often); sampled mallets /
            harp / plucked strings / harpsichord with PLUCK_SAMPLE_P (arp: half)
- lead      mono saw/square (2 osc, glide 20-150 ms, legato or always),
            sine/tri whistle (hiphop, vibrato 15-45 cents), supersaw lead (5-9 saws);
            sampled reed / brass / flute with LEAD_SAMPLE_P

Common ranges: velocity sensitivity 0.1-0.92 (level), filter velocity
0-1.5 oct (brightness), drive 0-0.6, resonance 0-0.85 (acid up to 0.97 with accent).
"""

from __future__ import annotations

import numpy as np

from gen.render.presets_synth_keys import fm_bass, fm_bell, fm_epiano, fm_pluck, make_organ, make_piano
from gen.render.presets_synth_poly import make_arp, make_pad, make_pluck, make_stab
from gen.render.presets_synth_util import pick_weighted
from gen.render.presets_synth_va import make_bass, make_lead, make_sub_bass

# Probability of wrapping a synth preset into a sampler preset (real samples
# with the synth preset as fallback), per (role-kind, family). Real samples
# are the default wherever the library has the instrument; the synth engines
# stay as the minority variation (user feedback 2026-12-19: "very artificial").
SAMPLE_P = {"piano": 0.95, "organ": 0.4, "epiano": 0.85}

# Sampled bass per style: (probability, preferred library instrument styles).
# The "synth finger bass" stand-in for an electric bass is always replaced by
# a real electric / upright bass (FINGER_BASS_P); synth bass kinds (analog,
# acid, reese, 808) stay synthesised more often in the electronic genres,
# where a synth bass IS the real instrument, and otherwise use sampled synth
# basses (NSynth) or real basses.
FINGER_BASS_P = 0.97
REAL_BASS = ["electric", "acoustic"]
BASS_SAMPLE = {
    "band": (0.97, REAL_BASS), "pop": (0.95, REAL_BASS),
    "hiphop": (0.5, ["electric", "acoustic", "synthetic"]), "house": (0.5, ["synthetic", "electronic", "electric"]),
    "techno": (0.45, ["synthetic", "electronic"]), "dnb": (0.45, ["synthetic", "electronic", "electric"]),
}

# Genres played by a band: synthetic engines are the exception for every role.
ACOUSTIC_STYLES = ("pop", "band")

# Sampled string sections / ensembles for the pad role.
PAD_STRINGS_P = {"pop": 0.85, "band": 0.92, "hiphop": 0.4, "house": 0.15, "techno": 0.05, "dnb": 0.2}

# Sampled mallets / harps / plucked strings / harpsichord / clav for the
# pluck role (arp: half of it), and real wind instruments for the lead role.
PLUCK_SAMPLE_P = {"pop": 0.85, "band": 0.92, "hiphop": 0.6, "house": 0.2, "techno": 0.1, "dnb": 0.15}
PLUCK_FAMILIES = ["mallet", "harp", "pluck", "harpsichord", "clav"]
LEAD_SAMPLE_P = {"pop": 0.85, "band": 0.92, "hiphop": 0.6, "house": 0.15, "techno": 0.05, "dnb": 0.1}
LEAD_FAMILIES = ["reed", "brass", "flute"]

# Chord-role sound families per style (weights).
CHORD_KINDS = {
    "house": {"stab": 0.35, "organ": 0.2, "piano": 0.2, "epiano": 0.1, "pad": 0.1, "bell": 0.05},
    "techno": {"stab": 0.6, "pad": 0.15, "bell": 0.1, "epiano": 0.05, "organ": 0.1},
    "dnb": {"pad": 0.35, "stab": 0.25, "epiano": 0.25, "piano": 0.15},
    "hiphop": {"epiano": 0.55, "piano": 0.25, "pad": 0.1, "organ": 0.1},
    "pop": {"piano": 0.45, "epiano": 0.3, "pad": 0.15, "organ": 0.1},
    "band": {"piano": 0.4, "organ": 0.35, "epiano": 0.25},
}

# Chance of an FM sound instead of the subtractive one for some roles.
FM_BASS_P = {"house": 0.1, "techno": 0.05, "dnb": 0.05, "hiphop": 0.05, "pop": 0.15, "band": 0.0}
FM_PLUCK_P = {"house": 0.15, "techno": 0.15, "dnb": 0.15, "hiphop": 0.4, "pop": 0.25, "band": 0.15}


def _maybe_sampled(p: dict, family: str, kind: str, rng: np.random.Generator,
                   prob: float | None = None, styles: list[str] | None = None,
                   exclude: list[str] | None = None, **params) -> dict:
    """Wrap `p` as a sampler preset (real samples, `p` as fallback) with
    probability `prob` (default SAMPLE_P[kind]); plain `p` when the sampler
    helper is missing. `styles` restricts the library instrument styles."""
    if rng.random() >= (SAMPLE_P.get(kind, 0.0) if prob is None else prob):
        return p
    try:
        from gen.render.presets_sampler import sampler_preset
    except ImportError:
        return p
    q = {"mode": "pitched", "family": family}
    if styles:
        q["styles"] = list(styles)
        q["any_style"] = True
    if exclude:
        q["exclude"] = list(exclude)
    label = family if isinstance(family, str) else kind
    return sampler_preset(q, fallback=p, rng=rng, name=f"sampled {label}", **params)


def _keys(kind: str, style: str, rng: np.random.Generator) -> dict:
    """Preset of a keys family (used by chords / piano / organ roles)."""
    acoustic = style in ACOUSTIC_STYLES  # pop / band: synth engines are the exception
    if kind == "piano":
        return _maybe_sampled(make_piano(style, rng), "piano", "piano", rng, 0.98 if acoustic else None)
    if kind == "organ":
        # Mostly electric (tonewheel / combo) organs; pipe organs are a rare colour.
        o_styles = ["electronic"] if rng.random() < 0.85 else None
        return _maybe_sampled(make_organ(style, rng), "organ", "organ", rng, 0.75 if acoustic else None,
                              styles=o_styles, exclude=["pedal"])
    if kind == "epiano":
        ep_kind = {"hiphop": "rhodes", "dnb": "rhodes"}.get(style)
        p = fm_epiano(rng, ep_kind if rng.random() < 0.6 else None)
        return _maybe_sampled(p, "epiano", "epiano", rng, 0.95 if acoustic else None)
    if kind == "bell":
        return fm_bell(rng)
    if kind == "pad":
        return _maybe_sampled(make_pad(style, rng), "strings", "strings", rng, PAD_STRINGS_P.get(style, 0.1),
                              ["acoustic"], exclude=["pizz", "stac"], release_s=float(rng.uniform(0.4, 1.2)))
    return make_stab(style, rng)


def make_synth_preset(role: str, style: str, rng: np.random.Generator) -> dict:
    """Random concrete preset for a pitched synth / keys role in `style`."""
    if role == "bass":
        if rng.random() < FM_BASS_P[style] * (0.3 if style in ACOUSTIC_STYLES else 1.0):
            return fm_bass(rng)
        p = make_bass(style, rng)
        prob, styles = BASS_SAMPLE.get(style, (0.3, None))
        if "finger" in p["name"]:
            prob, styles = FINGER_BASS_P, REAL_BASS
        return _maybe_sampled(p, "bass", "bass", rng, prob, styles)
    if role == "sub_bass":
        return make_sub_bass(style, rng)
    if role == "pad":
        return _maybe_sampled(make_pad(style, rng), "strings", "strings", rng, PAD_STRINGS_P.get(style, 0.1),
                              ["acoustic"], exclude=["pizz", "stac"], release_s=float(rng.uniform(0.4, 1.2)))
    if role == "chords":
        return _keys(pick_weighted(rng, CHORD_KINDS[style]), style, rng)
    if role == "piano":
        return _keys("piano", style, rng)
    if role == "organ":
        return _keys("organ", style, rng)
    if role == "lead":
        return _maybe_sampled(make_lead(style, rng), LEAD_FAMILIES, "wind lead", rng, LEAD_SAMPLE_P.get(style, 0.2),
                              exclude=["tuba", "pedal"], release_s=float(rng.uniform(0.08, 0.25)))
    if role in ("pluck", "arp"):
        if rng.random() < FM_PLUCK_P[style]:
            p = fm_bell(rng) if rng.random() < 0.35 else fm_pluck(rng)
        else:
            p = make_arp(style, rng) if role == "arp" else make_pluck(style, rng)
        # Arps stay synthetic more often in the electronic genres only.
        prob = PLUCK_SAMPLE_P.get(style, 0.2) * (0.5 if role == "arp" and style not in ("pop", "band") else 1.0)
        return _maybe_sampled(p, PLUCK_FAMILIES, "mallet / plucked", rng, prob,
                              release_s=float(rng.uniform(0.15, 0.5)))
    # Unknown pitched role: generic pluck (presets.make_preset maps unknown roles to "pluck").
    return make_pluck(style, rng)
