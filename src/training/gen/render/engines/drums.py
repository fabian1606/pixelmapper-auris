"""Drum synth engine ("drum_synth"): every DRUM_ROLE as a synthesised one-shot.

Preset params (made by `presets_drums.py`):
    voice      voice function name (see VOICES): kick, snare, clap, rim, hat,
               ride, crash, tom, shaker, tambourine, perc
    rr         round-robin variants (1-8): each has a tiny fixed pitch / decay /
               level offset and its own noise seed, like real RR samples
    rr_pitch   std of the per-variant pitch factor (e.g. 0.006 = 0.6 %)
    rr_decay   std of the per-variant decay factor
    vel_gamma  level curve: gain = vel ** vel_gamma (vel = 1 -> peak ~0.5)
    choke      True: a hit is cut by the next hit of the layer (808 tails,
               open hats; ride / crash get a slow damping instead of a cut)
    choke_fade_ms  fade length of a choke (default 4 ms)
    vel_buckets    brightness cache buckets (default 12; 5-6 for long cymbals)
    use_pitch, pitch_ref  optional: note.pitch transposes the voice by
               (pitch - pitch_ref) semitones (clamped to +-12)
    ...        voice-specific params (see the voice modules)

Rendering: timbre is cached per (brightness bucket, rr index[, pitch]) in a
`VoiceCache` (brightness folds velocity and tags together); level follows
the exact velocity. Tags: "ghost"
-> softer and darker, "accent" -> slightly louder and brighter.
"""

from __future__ import annotations

import numpy as np

from gen.render.engines.base import RenderContext, VoiceCache, place_voices
from gen.render.engines.drum_common import Hit, choke_cuts, scaled_choked
from gen.render.engines.drum_hats import crash, hat, ride
from gen.render.engines.drum_kick import kick
from gen.render.engines.drum_perc import perc, shaker, tambourine
from gen.render.engines.drum_snare import clap, rim, snare
from gen.render.engines.drum_toms import tom
from gen.score import Note

VOICES = {
    "kick": kick, "snare": snare, "clap": clap, "rim": rim, "hat": hat, "ride": ride,
    "crash": crash, "tom": tom, "shaker": shaker, "tambourine": tambourine, "perc": perc,
}

# Default voice per drum role (used when params lack "voice").
ROLE_VOICE = {
    "kick": "kick", "snare": "snare", "clap": "clap", "rim": "rim", "hat_closed": "hat",
    "hat_open": "hat", "ride": "ride", "crash": "crash", "tom_low": "tom", "tom_mid": "tom",
    "tom_high": "tom", "shaker": "shaker", "perc": "perc", "tambourine": "tambourine",
}

PEAK = 0.5  # peak of a vel = 1 hit without tags
N_BUCKETS = 12
# Tag classes: 0 = normal, 1 = ghost (softer, darker), 2 = accent (brighter).
TAG_GAIN = (1.0, 0.8, 1.1)
TAG_BRIGHT = (0.0, -0.22, 0.12)
BRIGHT_MAX = 1.2  # upper end of the brightness range


def tag_class(tags) -> int:
    """Tag class of a note (ghost wins over accent)."""
    if not tags:
        return 0
    if "ghost" in tags:
        return 1
    return 2 if "accent" in tags else 0


def brightness(vel: float, tc: int) -> float:
    """Timbre brightness 0.1..1.2 from velocity and tag class."""
    return float(np.clip(0.3 + 0.7 * max(vel, 0.0) ** 0.8 + TAG_BRIGHT[tc], 0.1, 1.2))


def rr_sequence(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Round-robin index per hit: random, never the same variant twice in a row."""
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    steps = rng.integers(1, k, n)  # offset 1..k-1 from the previous index
    seq = (np.cumsum(steps) + int(rng.integers(0, k))) % k
    return seq.astype(np.int64)


def render_bright(p: dict, b: float, sr: int, seed_rng: np.random.Generator,
                  pm: float = 1.0, dm: float = 1.0, voice: str | None = None) -> np.ndarray:
    """One normalised one-shot (peak = PEAK) at brightness `b`."""
    fn = VOICES[voice or p["voice"]]
    return fn(p, Hit(sr=sr, b=b, rng=seed_rng, pm=pm, dm=dm)) * PEAK


def render_voice(p: dict, vel: float, tc: int, rr: int, sr: int, seed_rng: np.random.Generator,
                 pm: float = 1.0, dm: float = 1.0, voice: str | None = None) -> np.ndarray:
    """One normalised one-shot (peak = PEAK) for velocity `vel` and tag class `tc`."""
    return render_bright(p, brightness(vel, tc), sr, seed_rng, pm, dm, voice)


def bright_bucket(b: float, nb: int) -> int:
    """Quantise a brightness (0..BRIGHT_MAX) into one of `nb` cache buckets."""
    return int(round(min(max(b, 0.0), BRIGHT_MAX) / BRIGHT_MAX * (nb - 1)))


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render a drum layer (dry, (ctx.n, 2))."""
    p = preset["params"]
    voice = p.get("voice") or ROLE_VOICE.get(preset.get("role", ""), "perc")
    sr = ctx.sr
    notes = sorted(notes, key=lambda nt: nt.t)
    k = max(1, int(p.get("rr", 4)))
    rr_idx = rr_sequence(len(notes), k, ctx.child_rng("drum_rr"))
    # Fixed per-variant offsets (pitch, decay, level, noise seed).
    var_rng = ctx.child_rng("drum_rr_vars")
    pms = 1.0 + var_rng.normal(0.0, p.get("rr_pitch", 0.006), k)
    dms = 1.0 + var_rng.normal(0.0, p.get("rr_decay", 0.04), k)
    lvls = 10 ** (var_rng.normal(0.0, 0.4, k) / 20.0)
    seeds = var_rng.integers(0, 2**31, k)
    gamma = float(p.get("vel_gamma", 1.6))
    use_pitch = bool(p.get("use_pitch", False))
    pref = float(p.get("pitch_ref", 60))
    cuts = choke_cuts(notes, sr, bool(p.get("choke", False)))
    fade = max(int(p.get("choke_fade_ms", 4.0) * sr / 1000.0), 1)
    nb = max(2, int(p.get("vel_buckets", N_BUCKETS)))
    cache = VoiceCache(max_items=1024)

    def voice_fn(note: Note, i: int) -> np.ndarray:
        """Cached timbre for this hit, scaled to its exact velocity."""
        tc = tag_class(note.tags)
        # Timbre key: quantised brightness (velocity and tags folded in).
        bb = bright_bucket(brightness(note.vel, tc), nb)
        r = int(rr_idx[i])
        semis = float(np.clip(note.pitch - pref, -12, 12)) if use_pitch else 0.0
        key = (bb, r, semis)

        def make() -> np.ndarray:
            """Render the variant (same seed across velocities of one rr slot)."""
            pm = pms[r] * 2 ** (semis / 12.0)
            return render_bright(p, bb / (nb - 1) * BRIGHT_MAX, sr,
                                 np.random.default_rng(int(seeds[r])), pm, dms[r], voice)

        buf = cache.get(key, make)
        g = max(note.vel, 0.0) ** gamma * TAG_GAIN[tc] * lvls[r]
        return scaled_choked(buf, g, cuts[i], fade)

    out = place_voices(notes, ctx, voice_fn)
    ctx.info["drum_synth"] = {"voice": voice, "name": preset.get("name", voice), "variants": len(cache._d)}
    return out
