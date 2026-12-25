"""Engine "piano": modal acoustic piano (see `piano_model.py` for the string
model) plus hammer noise, soundboard knock and pitch-dependent stereo.

Params schema (`preset["params"]`):
    b_scale       inharmonicity scale (0.5 .. 2; upright / small grand > 1)
    unison_cents  string detuning within a note (0.3 .. 2.5; honky-tonk > 4)
    strike        hammer strike position (1/7 .. 1/10 of the string)
    bright_hz     hammer brightness at vel 0.7; "vel_oct" octaves per velocity
    decay_scale   sustain length scale; "hf_damp" high-partial decay factor
    prompt_w      share of the fast "prompt" decay (0.65 .. 0.88), "prompt_ratio"
    release_s     damper time (T60) at C4, longer in the bass
    hammer        hammer noise level, "knock" soundboard knock level
    width         stereo width of the pitch-dependent pan (0..1, player view)
    una_corda     soft pedal: one string less, darker
    vel           {"sens", "curve"} level response
"""

from __future__ import annotations

import math

import numpy as np

from gen.render import dsp
from gen.render.engines.base import RenderContext, bucket_vel, place_voices, vel_bucket
from gen.render.engines.piano_model import (NO_DAMPER_FROM, fundamental_t60, partial_table, partials_kernel)
from gen.render.engines.synth_common import HeldCache, finish, median_pitch, normalise_gain, sorted_notes, vel_gain
from gen.score import Note

# Velocity (timbre) buckets of the held-voice cache.
VEL_BUCKETS = 7


def _hammer(n: int, sr: int, pitch: float, vel: float, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Hammer felt noise (bright, few ms) + soundboard knock (low, ~30 ms)."""
    m = min(n, int(0.05 * sr))
    t = np.arange(m) / sr
    out = np.zeros(n)
    lvl = float(p.get("hammer", 0.04)) * (0.3 + vel)
    nz = rng.uniform(-1, 1, m) * np.exp(-t / (0.002 + 0.004 * (1 - vel)))
    fc = min(1500.0 + 4000.0 * vel + 20.0 * max(pitch - 40, 0), 0.4 * sr)
    out[:m] += lvl * dsp.biquad(nz, "bp", fc, sr, q=0.7)
    knock = float(p.get("knock", 0.03)) * vel
    if knock > 0:
        f = 90.0 + 60.0 * rng.random()
        out[:m] += knock * np.sin(2 * math.pi * f * t) * np.exp(-t / 0.012)
    return out


def release_s(p: dict, pitch: int) -> float:
    """Damper time (T60, s) after the key is released: release_s at C4,
    longer in the bass; undamped treble strings ring out naturally."""
    t60 = fundamental_t60(pitch, float(p.get("decay_scale", 1.0)))
    if pitch >= NO_DAMPER_FROM:
        return t60 * 1.05
    return min(float(p.get("release_s", 0.25)) * 2.0 ** (-(pitch - 60) / 12.0 * 0.5), t60)


def render_voice(p: dict, pitch: int, vel: float, gate_s: float, sr: int, seed: int,
                 held: bool = False) -> np.ndarray:
    """One piano note (stereo), sample 0 = onset. `held=True`: the undamped
    note for gate_s seconds (or until it has died away); HeldCache then applies
    a uniform damper release. The full render (used for the level reference)
    damps high partials faster."""
    rng = np.random.default_rng(seed)
    tab = partial_table(p, pitch, vel, sr, rng)
    damper = pitch < NO_DAMPER_FROM
    t_rel0 = release_s(p, pitch) if damper else 1e6
    # Dampers stop high partials faster than the fundamental.
    t_rel = t_rel0 / (1.0 + tab["f"] / 3000.0)
    t60 = fundamental_t60(pitch, float(p.get("decay_scale", 1.0)))
    if held:
        end = min(gate_s, t60 * 1.05)
        gate_s = end + 1.0  # no damping inside the held buffer
    else:
        end = min(gate_s + (min(t_rel0, t60) if damper else t60) * 1.05, t60 * 1.05)
        end = max(end, gate_s + 0.02 if gate_s < t60 else 0.05)
    n = int(end * sr) + 1
    # Bass strings have a weaker prompt sound (measured on a sampled grand:
    # A0 loses ~5 dB in the first second, mid notes ~15 dB).
    prompt_w = float(p.get("prompt_w", 0.8)) * float(np.clip(0.55 + (pitch - 33) / 60.0, 0.55, 1.0))
    y = partials_kernel(tab["f"], tab["a"], tab["t60"], tab["pan"], tab["ph"], prompt_w,
                        float(p.get("prompt_ratio", 0.1)), int(gate_s * sr), t_rel, n, float(sr))
    y += _hammer(n, sr, pitch, vel, p, rng)[:, None]
    # Pitch-dependent pan (bass left, treble right as seen from the player).
    pan = float(np.clip((pitch - 64) / 30.0, -1, 1)) * float(p.get("width", 0.5))
    gl, gr = dsp.pan_gains(pan)
    y[:, 0] *= gl
    y[:, 1] *= gr
    # Hammer contact: 1..2.5 ms rise (faster when louder), smooth tail end.
    att = int((0.0025 - 0.0015 * vel) * sr)
    y[:att] *= np.linspace(0.0, 1.0, att, endpoint=False)[:, None]
    vs = p.get("vel", {})
    y *= vel_gain(vel, float(vs.get("sens", 0.85)), float(vs.get("curve", 1.7)))
    return dsp.fade_edges(y, sr, 0.0, 10.0)


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render the dry stereo stem (ctx.n, 2) of a piano layer."""
    p = preset.get("params", {})
    sr = ctx.sr
    out = np.zeros((ctx.n, 2))
    notes = sorted_notes(notes)
    if not notes:
        return out
    # Timbre is cached per 7 velocity buckets; the exact velocity level is
    # applied as a gain on top (no audible level steps between buckets).
    cache = HeldCache(lambda key, length: render_voice(p, key[0], bucket_vel(key[1], VEL_BUCKETS), length, sr,
                                                       key[0] * 1009 + key[1] * 31, held=True), sr, min_len_s=2.0)
    vs = p.get("vel", {})

    def lvl(v: float) -> float:
        return vel_gain(v, float(vs.get("sens", 0.85)), float(vs.get("curve", 1.7)))
    ref_d = float(np.clip(np.median([nt.dur for nt in notes]), 0.05, 2.0))
    gain = normalise_gain(lambda: render_voice(p, median_pitch(notes), 1.0, ref_d, sr, 1))

    def voice(nt: Note, i: int) -> np.ndarray:
        vb = vel_bucket(nt.vel, VEL_BUCKETS)
        return cache.note((nt.pitch, vb), max(nt.dur, 0.01), release_s(p, nt.pitch),
                          lvl(nt.vel) / max(lvl(bucket_vel(vb, VEL_BUCKETS)), 1e-6))
    place_voices(notes, ctx, voice, out)
    out *= gain
    ctx.info.update({"engine": "piano", "name": preset.get("name", ""), "gain": round(gain, 4),
                     "cached_voices": cache.renders})
    return finish(out, sr, dc_hz=15.0)
