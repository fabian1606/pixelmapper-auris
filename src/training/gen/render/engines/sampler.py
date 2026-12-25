"""Sample playback engine ("sampler") with a mandatory engine fallback.

Preset format: see `gen.render.presets_sampler`. Two modes (`query.mode`):

- "drum": one-shots of a drum role from `gen.sounds.library.SampleLibrary`.
  Kit / sample / round-robin pool selection in `sampler_select.py`; samples
  are cleaned and cached in `sampler_audio.py`. Per hit: velocity layer
  (when the pool has several), round robin without immediate repeats (with a
  single sample: 4 tiny synthetic variants, +-0.4 % pitch, +-0.4 dB), level
  `vel ** vel_gamma`, low velocities / ghosts darkened with a one-pole LP.
  A single sample is normalised to peak 0.5; velocity-layer pools share one
  normalisation so the natural layer levels stay. Kick samples whose body
  rises later than KICK_MAX_RISE_MS are skipped (the next candidates are used).
- "pitched": multi-sample instruments (`sampler_pitched.py`).

Whenever the library is None, has no matching sample, or raises, the
`fallback` preset is rendered with its own engine and `ctx.info["sampler"]`
is "fallback"; otherwise "samples" and `ctx.info["samples"]` lists the ids.
"""

from __future__ import annotations

import numpy as np

from gen.render.dsp import onepole_lp, resample_hermite
from gen.render.engines.base import RenderContext, VoiceCache, place_voices, vel_bucket
from gen.render.engines.drum_common import choke_cuts, scaled_choked
from gen.render.engines.drums import TAG_GAIN, rr_sequence, tag_class
from gen.render.engines.sampler_audio import body_rise_ms, prepared
from gen.render.engines.sampler_select import HF_ROLES, build_pool, candidates
from gen.score import Note

PEAK = 0.5
# Median crest (peak_db - max momentary loudness, dB) of the library samples per role (2026-12-19).
REF_CREST_DB = {"hat_closed": 17.0, "hat_open": 12.0, "shaker": 19.0, "ride": 16.0, "crash": 11.0, "tambourine": 15.5}
MAX_CREST_ATT_DB = 10.0
N_SYNTH_RR = 4  # synthetic round-robin variants when only one sample exists
KICK_MAX_RISE_MS = 20.0  # kick samples whose body needs longer to rise are not used
MAX_KICK_RETRIES = 12  # at most this many late kick samples are skipped per layer


class NoSamples(Exception):
    """The library has nothing matching the query."""


def _fallback(preset: dict, notes: list[Note], ctx: RenderContext, reason: str) -> np.ndarray:
    """Render the preset's fallback with its own engine."""
    from gen.render.engines import get_engine

    fb = preset.get("fallback")
    ctx.info["sampler"] = "fallback"
    ctx.info["sampler_reason"] = reason
    if not fb:
        return np.zeros((ctx.n, 2))
    fb = dict(fb)
    fb.setdefault("role", preset.get("role"))
    # A fallback may ask to sit lower in the mix (synthetic voice): the mixer adds it.
    if fb.get("mix_trim_db"):
        ctx.info["level_trim_db"] = float(fb["mix_trim_db"])
    return get_engine(fb["engine"])(fb, notes, ctx)


def darken(x: np.ndarray, vel: float, sr: int) -> np.ndarray:
    """One-pole low-pass for low velocities (no-op near full velocity)."""
    fc = 2000.0 * 10 ** (1.0 * min(max(vel, 0.0), 1.0))
    return onepole_lp(x, fc, sr) if fc < 15000.0 else x


def _render_drums(p: dict, notes: list[Note], ctx: RenderContext, lib) -> np.ndarray:
    """Drum one-shot playback (see module docstring)."""
    q = p["query"]
    sr = ctx.sr
    cands, kit = candidates(lib, q["role"], q.get("styles") or [], bool(q.get("any_style", False)),
                            bool(p.get("use_kit", True)), ctx.score_seed, float(p.get("pick", 0.0)))
    groups = build_pool(cands, float(p.get("pick", 0.0)), int(p.get("pool", 3)))
    if not groups:
        raise NoSamples(q["role"])
    if q["role"] == "kick":
        # Kicks must speak on the note: skip samples whose body swells late (see sampler_audio.body_rise_ms).
        cands, rejected = list(cands), 0
        while rejected < MAX_KICK_RETRIES and len(cands) > 1:
            late = [s for g in groups for s in g if body_rise_ms(prepared(lib, s.id, sr)[0], sr) > KICK_MAX_RISE_MS]
            if not late:
                break
            cands = [c for c in cands if c.id not in {s.id for s in late}] or cands[:1]
            rejected += len(late)
            groups = build_pool(cands, float(p.get("pick", 0.0)), int(p.get("pool", 3)))
        if rejected:
            ctx.info["kick_late_rejected"] = rejected
    audio = {s.id: prepared(lib, s.id, sr) for g in groups for s in g}
    if max(pk for _, pk in audio.values()) <= 0:
        raise NoSamples("silent samples")
    if len(groups) > 1:
        common = PEAK / max(pk for _, pk in audio.values())
        norms = {i: common for i in audio}
    else:
        norms = {i: PEAK / max(pk, 1e-9) for i, (_, pk) in audio.items()}
    # Sustained, noise-like samples (shakers, washy hats / cymbals) are much
    # louder than a short hit at the same peak: turn them down by their
    # missing crest factor (manifest peak_db - loudness vs the role's REF_CREST_DB).
    if q["role"] in HF_ROLES:
        crest = float(np.median([s.peak_db - s.loudness for g in groups for s in g]))
        att = 10 ** (-min(max(REF_CREST_DB.get(q["role"], 16.0) - crest, 0.0), MAX_CREST_ATT_DB) / 20.0)
        norms = {i: v * att for i, v in norms.items()}
    notes = sorted(notes, key=lambda nt: nt.t)
    seq = rr_sequence(len(notes), 64, ctx.child_rng("sampler_rr"))
    vrng = ctx.child_rng("sampler_vars")
    v_ratio = np.concatenate([[1.0], 1.0 + vrng.normal(0, 0.004, N_SYNTH_RR - 1)])
    v_lvl = np.concatenate([[1.0], 10 ** (vrng.normal(0, 0.4, N_SYNTH_RR - 1) / 20)])
    gamma = float(p.get("vel_gamma", 1.6))
    vel_lp = bool(p.get("vel_lp", True))
    cuts = choke_cuts(notes, sr, bool(p.get("choke", False)))
    fade = max(int(0.004 * sr), 1)
    cache = VoiceCache(max_items=512)
    used: set[str] = set()

    def voice_fn(note: Note, i: int) -> np.ndarray:
        """Pick layer / round robin, return the scaled one-shot."""
        grp = groups[min(len(groups) - 1, int(max(note.vel, 0.0) * len(groups)))]
        if len(grp) > 1:
            smp, var = grp[int(seq[i]) % len(grp)], 0
        else:
            smp, var = grp[0], int(seq[i]) % N_SYNTH_RR
        tc = tag_class(note.tags)
        vb = vel_bucket(note.vel) if vel_lp else 0
        used.add(smp.id)

        def make() -> np.ndarray:
            """Cleaned sample, synthetic variant pitch, velocity darkening."""
            x = np.asarray(audio[smp.id][0], dtype=np.float64)
            if var:
                x = resample_hermite(x, float(v_ratio[var]), sr)
            if vel_lp:
                x = darken(x, vb / 11.0 * (0.8 if tc == 1 else 1.0), sr)
            return x * norms[smp.id]

        buf = cache.get((smp.id, var, vb, tc), make)
        g = max(note.vel, 0.0) ** gamma * TAG_GAIN[tc] * float(v_lvl[var])
        return scaled_choked(buf, g, cuts[i], fade)

    out = place_voices(notes, ctx, voice_fn)
    ctx.info["sampler"] = "samples"
    ctx.info["samples"] = sorted(used)
    ctx.info["kit"] = kit
    return out


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render a sampler layer, or its fallback when samples are unavailable."""
    lib = ctx.library
    if lib is None:
        return _fallback(preset, notes, ctx, "no library")
    p = preset.get("params", {})
    try:
        if p.get("query", {}).get("mode", "drum") == "pitched":
            from gen.render.engines.sampler_pitched import render_pitched

            out = render_pitched(p, notes, ctx, lib)
        else:
            out = _render_drums(p, notes, ctx, lib)
    except NoSamples as e:
        return _fallback(preset, notes, ctx, f"no samples: {e}")
    except Exception as e:  # noqa: BLE001 - any library problem -> fallback
        return _fallback(preset, notes, ctx, f"error: {type(e).__name__}: {e}")
    if not np.all(np.isfinite(out)):
        return _fallback(preset, notes, ctx, "non-finite output")
    return out
