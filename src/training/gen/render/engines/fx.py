"""FX engine ("fx"): risers, downlifters, impacts and noise sweeps.

Every note is one effect; `preset["params"]["kind"]` picks the generator:
- "riser"       noise + detuned (super)saw rising in pitch over note.dur,
                filter opening, level rising from `start_db` to 0 dB; ends at
                the note end with a short fade (it "lands" on the next downbeat)
- "downlifter"  starts loud at the onset (3 ms attack), pitch/filter falling,
                level decaying over note.dur
- "impact"      boom: sine dropping from boom_f0 to boom_f1 + noise burst +
                long filtered-noise tail; full energy at sample 0; length is
                the tail length (note.dur is ignored)
- "sweep"       filtered white noise, BP/LP/HP cutoff sweeping up or down over
                note.dur (tags "up"/"down" override the preset direction)
Each effect buffer is normalised to peak 0.5 * vel ** vel_gamma. Noise is
independent per channel (wide), tonal parts are shared (centred).
Params and ranges: see presets_misc.py.
"""

from __future__ import annotations

import numpy as np

from gen.render.dsp import db_to_amp, midi_to_hz, onepole_hp, osc_polyblep, svf
from gen.render.engines.base import RenderContext, place_voices
from gen.score import Note


def _sweep(n: int, f_a: float, f_b: float, shape: float) -> np.ndarray:
    """Exponential frequency sweep f_a -> f_b with progress x ** shape."""
    x = np.linspace(0.0, 1.0, n) ** shape
    return f_a * (f_b / f_a) ** x


def _fades(y: np.ndarray, sr: int, fi_ms: float, fo_ms: float) -> np.ndarray:
    """Raised-cosine fade in/out on a (n,2) buffer, in place."""
    n = y.shape[0]
    for ms, sl, rev in ((fi_ms, slice(0, None), False), (fo_ms, slice(None, None), True)):
        m = min(int(ms * sr / 1000.0), n)
        if m <= 0:
            continue
        w = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, m))
        if rev:
            y[n - m:] *= w[::-1, None]
        else:
            y[:m] *= w[:, None]
    return y


def _stereo_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """Independent white noise for L and R, (n,2)."""
    return rng.standard_normal((n, 2))


def _supersaw(freq: np.ndarray, sr: int, n_saws: int, detune_cents: float, rng: np.random.Generator) -> np.ndarray:
    """Sum of detuned band-limited saws following the frequency curve."""
    out = np.zeros(freq.shape[0])
    for k in range(n_saws):
        d = 0.0 if n_saws == 1 else (k / (n_saws - 1) - 0.5) * 2.0 * detune_cents
        out += osc_polyblep(freq * 2.0 ** (d / 1200.0), float(sr), 0, 0.5, float(rng.random()))
    return out / np.sqrt(n_saws)


def _tonal_pitch(pitch: int) -> float:
    """Fold a note pitch into the 45..69 MIDI range used for tonal sweeps."""
    p = int(pitch)
    while p > 69:
        p -= 12
    while p < 45:
        p += 12
    return float(p)


def riser(note: Note, p: dict, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Rising noise + saw, ends at the note end."""
    n = max(int(note.dur * sr), int(0.25 * sr))
    x = np.linspace(0.0, 1.0, n)
    fc = _sweep(n, p["f_lo"], p["f_hi"], p.get("filter_shape", 1.5))
    y = p["noise_mix"] * svf(_stereo_noise(rng, n), fc, 0.5 + 3.0 * p.get("res", 0.3), sr, "bp" if p.get("bp") else "lp")
    if p["tone_mix"] > 0:
        f0 = midi_to_hz(_tonal_pitch(note.pitch))
        fr = _sweep(n, f0, f0 * 2.0 ** (p["pitch_rise_st"] / 12.0), p.get("pitch_shape", 1.3))
        tone = svf(_supersaw(fr, sr, p.get("n_saws", 5), p.get("detune_cents", 20.0), rng), fc * 1.5, 0.8, sr, "lp")
        y = y + p["tone_mix"] * 0.5 * tone[:, None]
    env = db_to_amp(p.get("start_db", -30.0) * (1.0 - x ** p.get("level_shape", 1.0)))
    return _fades(y * env[:, None], sr, 5.0, p.get("end_fade_ms", 15.0))


def downlifter(note: Note, p: dict, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Falling noise + saw, loud at the onset, decaying over note.dur."""
    n = max(int(note.dur * sr), int(0.4 * sr))
    x = np.linspace(0.0, 1.0, n)
    fc = _sweep(n, p["f_hi"], p["f_lo"], p.get("filter_shape", 0.6))
    y = p["noise_mix"] * svf(_stereo_noise(rng, n), fc, 0.7 + 2.0 * p.get("res", 0.2), sr, "lp")
    if p["tone_mix"] > 0:
        f0 = midi_to_hz(_tonal_pitch(note.pitch) + 12.0)
        fr = _sweep(n, f0, f0 * 2.0 ** (-p["pitch_fall_st"] / 12.0), p.get("pitch_shape", 0.7))
        tone = svf(_supersaw(fr, sr, p.get("n_saws", 3), p.get("detune_cents", 15.0), rng), fc, 0.8, sr, "lp")
        y = y + p["tone_mix"] * 0.5 * tone[:, None]
    env = db_to_amp(p.get("end_db", -40.0) * x ** p.get("level_shape", 0.7))
    return _fades(y * env[:, None], sr, 3.0, 20.0)


def impact(note: Note, p: dict, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Boom + noise burst + long tail; energy at sample 0."""
    n = int(p["tail_decay_s"] * sr)
    t = np.arange(n) / sr
    fr = p["boom_f1"] + (p["boom_f0"] - p["boom_f1"]) * np.exp(-t / p["boom_drop_s"])
    # Sine starts near phase 0 (no step), the low-passed noise burst carries the
    # deliberate transient at sample 0 (allowed for percussive one-shots).
    boom = np.sin(2.0 * np.pi * np.cumsum(fr) / sr) * np.exp(-6.9 * t / p["boom_decay_s"])
    burst = svf(_stereo_noise(rng, n), p["noise_lp"], 0.7, sr, "lp") * np.exp(-6.9 * t / p["noise_decay_s"])[:, None]
    tail = svf(_stereo_noise(rng, n), p.get("tail_lp", 2500.0), 0.6, sr, "lp")
    tail *= (np.exp(-6.9 * t / p["tail_decay_s"]) * np.minimum(t / 0.02, 1.0))[:, None]
    y = boom[:, None] + p.get("burst_mix", 0.5) * burst + p.get("tail_mix", 0.3) * tail
    y = onepole_hp(y, 18.0, sr)
    return _fades(y, sr, 0.0, 30.0)


def noise_sweep(note: Note, p: dict, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Filtered white noise with a cutoff sweep over note.dur."""
    n = max(int(note.dur * sr), int(0.2 * sr))
    tags = set(note.tags or ())
    up = ("up" in tags) or (p.get("direction", "up") == "up" and "down" not in tags)
    fa, fb = (p["f_lo"], p["f_hi"]) if up else (p["f_hi"], p["f_lo"])
    fc = _sweep(n, fa, fb, p.get("filter_shape", 1.0))
    y = svf(_stereo_noise(rng, n), fc, 0.6 + 4.0 * p.get("res", 0.3), sr, p.get("filter", "bp"))
    x = np.linspace(0.0, 1.0, n)
    # Level follows the sweep direction (swells into / out of the change).
    env = db_to_amp(p.get("depth_db", -18.0) * ((1.0 - x) if up else x))
    return _fades(y * env[:, None], sr, 10.0, 25.0)


KINDS = {"riser": riser, "downlifter": downlifter, "impact": impact, "sweep": noise_sweep}


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render an fx layer (dry, stereo (n,2))."""
    p = preset["params"]
    fn = KINDS[p.get("kind", "riser")]

    def voice(note: Note, i: int) -> np.ndarray:
        """One effect, normalised to the level rule."""
        y = fn(note, p, ctx.sr, ctx.child_rng("fx", i))
        pk = float(np.max(np.abs(y)))
        lvl = 0.5 * max(note.vel, 0.0) ** p.get("vel_gamma", 1.0)
        return y * (lvl / pk) if pk > 0 else y

    out = place_voices(notes, ctx, voice)
    ctx.info["fx"] = {"kind": p.get("kind"), "n": len(notes)}
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
