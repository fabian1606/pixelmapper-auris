"""Guitar engine ("guitar"): extended Karplus-Strong strings + body or amp.

Every note is one string pluck rendered at its own onset (strums arrive from
the composition as one note per string with their own small time offsets;
nothing is added here). Per note: pitch with a small fixed per-pitch detune,
velocity -> level and pick brightness, tags
    "palm_mute" / "mute"  short, dark, slightly quieter (palm mute)
    "dead"                 fully choked percussive "chk" (funk scratch)
    "up"                   up-strum: slightly softer / brighter pick angle
    "ghost"                softer, darker pick
After `note.dur` the string is damped over `release_s`. The summed layer then
goes through the acoustic body (two slightly different IRs for L/R) or the
amp + cabinet chain; the chain output is calibrated so a single open E3 at
vel = 1 peaks at 0.5.

Preset params (see presets_misc.py for ranges): body ("acoustic" |
"electric"), amp ("none" | "clean" | "crunch" | "distorted"), t60, t60_exp,
t60_hi, hardness, pick_pos, pickup_pos, release_s, detune_cents, vel_gamma,
mute_amount, mute_t60, max_ring_s, body_size, body_mix, pre_gain_db,
mid_hump_db, bass_db, mid_db, treble_db, cab_lp_hz, cab_spread.
"""

from __future__ import annotations

import math

import numpy as np

from gen.render.dsp import midi_to_hz, onepole_hp
from gen.render.engines.base import RenderContext, place_voices
from gen.render.engines.guitar_amp import amp_chain, apply_body, body_ir
from gen.render.engines.guitar_string import pluck
from gen.score import Note

MUTE_TAGS = ("palm_mute", "mute")
REF_PITCH = 52  # E3, calibration note


def _note_params(p: dict, note: Note) -> dict:
    """Per-note string parameters from preset + velocity + tags."""
    tags = set(note.tags or ())
    vel = float(min(max(note.vel, 0.0), 1.0))
    f0 = float(midi_to_hz(note.pitch))
    mute = max(p.get("mute_amount", 0.0), 1.0 if tags & set(MUTE_TAGS) else 0.0)
    t60_open = p["t60"] * (82.4 / f0) ** p.get("t60_exp", 0.5)
    # Geometric blend between the open and the muted decay time.
    t60 = math.exp((1 - mute) * math.log(t60_open) + mute * math.log(p.get("mute_t60", 0.15)))
    t60_hi = min(p["t60_hi"] * (1.0 - 0.8 * mute), t60)
    hard = p["hardness"] * (1.0 - 0.45 * mute)
    level = 0.5 * vel ** p.get("vel_gamma", 1.5) * (1.0 - 0.3 * mute)
    if "up" in tags:
        hard *= 1.1
        level *= 0.9
    if "ghost" in tags:
        hard *= 0.6
    if "dead" in tags:
        t60, t60_hi, hard, level = 0.03, 0.01, min(1.0, hard * 1.3), level * 0.7
    return {"f0": f0, "vel": vel, "t60": max(t60, 0.02), "t60_hi": max(t60_hi, 0.005),
            "hard": min(max(hard, 0.02), 1.0), "level": level, "mute": mute}


def _string_note(p: dict, note: Note, rng: np.random.Generator, sr: int, detune: float) -> np.ndarray:
    """One normalised string note (mono)."""
    q = _note_params(p, note)
    f0 = q["f0"] * 2.0 ** (detune / 1200.0)
    rel = p.get("release_s", 0.08) * (0.6 if q["mute"] > 0.5 else 1.0)
    y = pluck(f0, sr, q["vel"], max(note.dur, 0.01), rng, t60=q["t60"], t60_hi=q["t60_hi"],
              hardness=q["hard"], pick_pos=p.get("pick_pos", 0.13), release_s=rel,
              pickup_pos=p.get("pickup_pos", 0.0), max_s=p.get("max_ring_s", 6.0))
    pk = np.max(np.abs(y))
    return y * (q["level"] / pk) if pk > 0 else y


def _chain(p: dict, x: np.ndarray, sr: int, ctx_rng_body) -> np.ndarray:
    """Body (acoustic) or amp+cab (electric) on the summed mono layer -> (n,2)."""
    if p.get("body", "electric") == "acoustic" or p.get("amp", "none") == "none":
        rb = ctx_rng_body()
        size, mix = p.get("body_size", 1.0), p.get("body_mix", 0.7)
        irs = [body_ir(sr, rb, size), body_ir(sr, rb, size)]
        y = np.stack([apply_body(x, ir, mix) for ir in irs], axis=1)
    else:
        y = amp_chain(x, sr, p)
    return onepole_hp(y, 20.0, sr)


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render a guitar layer (dry, stereo (n,2))."""
    p = preset["params"]
    sr = ctx.sr
    # Fixed small detune per MIDI pitch (a string slightly out of tune stays so).
    detunes = np.clip(ctx.child_rng("detune").normal(0.0, p.get("detune_cents", 1.5), 128), -4.0, 4.0)
    rng = ctx.child_rng("pick")

    def voice(note: Note, i: int) -> np.ndarray:
        """Normalised string note at its onset."""
        return _string_note(p, note, rng, sr, float(detunes[int(note.pitch) % 128]))

    mono = place_voices(notes, ctx, voice)[:, 0].copy()
    # Calibration: open E3 notes at vel 1 through the same chain peak at 0.5
    # (median over a few separated plucks, since the excitation is random).
    ref_note = Note(t=0.0, dur=0.4, pitch=REF_PITCH, vel=1.0, grid_t=0.0, tags=[])
    seg = int(0.6 * sr)
    ref = np.zeros(5 * seg)
    for k in range(5):
        r = _string_note({**p, "mute_amount": 0.0}, ref_note, np.random.default_rng(7 + k), sr, 0.0)[:seg]
        ref[k * seg:k * seg + r.shape[0]] = r
    ref_out = np.abs(_chain(p, ref, sr, lambda: ctx.child_rng("body"))).max(axis=1)
    peaks = [ref_out[k * seg:(k + 1) * seg].max() for k in range(5)]
    gain = 0.5 / max(float(np.median(peaks)), 1e-9)
    out = _chain(p, mono, sr, lambda: ctx.child_rng("body")) * gain
    ctx.info["guitar"] = {"body": p.get("body"), "amp": p.get("amp"), "calib_gain_db": float(20 * np.log10(gain))}
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
