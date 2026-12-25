"""Drum presets: `make_drum_preset(role, style, rng) -> dict`.

Returns either a "drum_synth" preset or (with a style-dependent probability)
a "sampler" preset whose "fallback" is a full drum_synth preset, so the layer
always renders even without a sample library.

Probability of sample playback per style (`SAMPLE_PROB`): band 0.97, pop
0.93, hiphop 0.9, dnb 0.9, house 0.85, techno 0.8.

Synth kinds per role and style (weights in presets_drums_tables.KIND_WEIGHTS):
- kick: house 909 / 808 / punchy; techno 909 / rumble (drive 0.5-0.85) / 808;
  dnb acoustic / punchy; hiphop 808 (decay 0.5-2.0 s, slow sweep) / acoustic;
  pop punchy / 808 / acoustic; band acoustic. End pitch 40-70 Hz, sweep ratio
  1.4-8, sweep tau 8-90 ms, decay 0.15-2.0 s, click 0-0.8, drive 0-0.85.
- snare: 909 / 808 / acoustic (wires) / tight (dnb) / snappy (hiphop, pop):
  body 160-320 Hz, body decay 50-200 ms, noise decay 0.1-0.35 s, noise HP
  0.3-3.5 kHz, noise LP 7-15 kHz, tone mix 0.2-0.7.
- clap: 3-5 bursts, spacing 6-14 ms, tail 0.1-0.35 s, band-pass 0.9-1.8 kHz.
- rim: two modes 420-900 Hz + 1.45-2.6 kHz, decay 20-60 ms.
- hat_closed: 808 six-square / noise / acoustic; HP 4.5-10 kHz, decay
  25-120 ms; hat_open same sources, decay 0.25-1.2 s, choked by itself.
- ride: metallic cluster + 10-20 bell partials (0.3-7 kHz), decay 1-3.5 s.
- crash: noise + metal, closing LP 10-17 kHz, decay 1.5-4.5 s.
- toms: low 75-110 Hz, mid 110-160 Hz, high 160-240 Hz; electronic (1 mode,
  sweep 30-80 %) or acoustic (3-4 modes, sweep 5-20 %), decay 0.3-0.8 s.
- shaker: 40-150 ms, band-pass 4.5-9 kHz; tambourine: 0.12-0.45 s, jingles
  4-13 kHz; perc: conga 180-330 Hz, bongo 330-520 Hz, cowbell 460-650 Hz,
  woodblock 0.7-1.3 kHz, clave 2-2.8 kHz, agogo 0.6-1 kHz.
Common: rr 2-8 variants (pitch std 0.2-1.2 %, decay std 2-6 %), velocity
level curve vel ** (1.2..2.0).
"""

from __future__ import annotations

import numpy as np

from gen.render.presets_drums_tables import ACOUSTIC_KINDS, KIND_WEIGHTS, ROLE_TABLE, TOM_F0
from gen.render.presets_sampler import GENRE_SAMPLE_STYLES, sampler_preset

SAMPLE_PROB = {"band": 0.97, "hiphop": 0.9, "pop": 0.93, "dnb": 0.9, "house": 0.85, "techno": 0.8}

# Human-readable role nouns for preset names.
_ROLE_NOUN = {"hat_closed": "closed hat", "hat_open": "open hat", "tom_low": "low tom", "tom_mid": "mid tom",
              "tom_high": "high tom"}


def _draw(spec, rng: np.random.Generator):
    """Uniform draw for a (lo, hi) range (ints stay ints), plain values pass."""
    if isinstance(spec, tuple) and len(spec) == 2:
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return int(rng.integers(lo, hi + 1))
        return float(lo + (hi - lo) * rng.random())
    return spec


def _pick_kind(table: dict, voice: str, style: str, rng: np.random.Generator) -> str:
    """Weighted kind choice for (voice, style); uniform when no weights."""
    w = KIND_WEIGHTS.get(voice, {}).get(style)
    kinds = sorted(table) if not w else sorted(w)
    probs = np.array([w[k] for k in kinds]) if w else np.ones(len(kinds))
    return str(kinds[int(rng.choice(len(kinds), p=probs / probs.sum()))])


def drum_synth_preset(role: str, style: str, rng: np.random.Generator) -> dict:
    """Random drum_synth preset for a drum `role` in `style`."""
    table, voice = ROLE_TABLE[role]
    kind = _pick_kind(table, voice, style, rng)
    params = {k: _draw(v, rng) for k, v in table[kind].items()}
    params["voice"] = voice
    if voice == "perc":
        params["kind"] = kind
    if voice == "tom":
        params["f0"] = _draw(TOM_F0[role], rng)
        params["decay"] *= {"tom_low": 1.15, "tom_mid": 1.0, "tom_high": 0.85}[role]
    # Style tweaks: techno grit, hiphop long boomy 808s.
    if style == "techno" and voice in ("kick", "snare", "clap") and rng.random() < 0.5:
        params["drive"] = max(params.get("drive", 0.0), _draw((0.3, 0.7), rng))
    if style == "hiphop" and voice == "kick" and kind == "808":
        params["decay"] = _draw((0.8, 2.0), rng)
    acoustic = kind in ACOUSTIC_KINDS or style == "band"
    params["rr"] = int(rng.integers(3, 9) if acoustic else rng.integers(2, 6))
    if voice in ("ride", "crash"):
        # Long cymbal variants are expensive to render: 2-4 round robins.
        params["rr"] = int(rng.integers(2, 5))
    params["rr_pitch"] =_draw((0.004, 0.012) if acoustic else (0.002, 0.006), rng)
    params["rr_decay"] = _draw((0.03, 0.06) if acoustic else (0.02, 0.04), rng)
    params["vel_gamma"] = _draw((1.2, 2.0), rng)
    params.setdefault("choke", False)
    noun = _ROLE_NOUN.get(role, role)
    name = noun if kind == voice or kind == role else f"{kind} {noun}"
    return {"engine": "drum_synth", "name": name, "params": params}


def make_drum_preset(role: str, style: str, rng: np.random.Generator) -> dict:
    """Preset for a drum `role`: sample playback (with synth fallback) or synth."""
    synth = drum_synth_preset(role, style, rng)
    if rng.random() >= SAMPLE_PROB.get(style, 0.7):
        return synth
    query = {"mode": "drum", "role": role, "styles": list(GENRE_SAMPLE_STYLES.get(style, [])),
             "any_style": style == "pop"}
    # Single-instrument roles must not alternate between different samples.
    pool = 1 if role in ("perc", "crash") else None
    extra = {"pool": pool} if pool else {}
    return sampler_preset(query, synth, rng, name=f"sampled {_ROLE_NOUN.get(role, role)}", **extra)
