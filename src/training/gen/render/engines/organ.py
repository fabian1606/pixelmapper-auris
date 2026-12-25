"""Engine "organ": tonewheel organ (Hammond-ish) with drawbars, key click,
percussion, overdrive and rotary speaker.

Per note: 9 sine drawbars at the footage ratios (16', 5 1/3', 8', 4',
2 2/3', 2', 1 3/5', 1 1/3', 1'); each drawbar step is 3 dB; wheels above
~5.9 kHz fold back one octave (like the real tonewheel set). Each drawbar's
key contact closes a fraction of a millisecond apart, plus a short filtered
noise "key click". Percussion (2nd or 3rd harmonic, fast/slow decay) only
sounds on notes played while no other key is held (single trigger).
On the summed stem: optional overdrive, then the rotary speaker
(`organ_leslie.py`) or a plain mono/stereo output.

Params schema (`preset["params"]`):
    drawbars   9 ints 0..8
    click      key click level 0..1
    perc       {"harm": 2|3, "decay_s", "level"} or None
    drive      0..1 overdrive, "drive_kind"
    leslie     {"speed": slow|fast, "mix" 0..1} or None
    vel        {"sens"} (tonewheel organs barely respond to velocity)
    release_s  key release (5..80 ms)
    tone_hz    gentle low-pass (organ "tone" knob / cabinet)
"""

from __future__ import annotations

import math

import numpy as np

from gen.render import dsp
from gen.render.engines.base import RenderContext, place_voices
from gen.render.engines.organ_leslie import leslie
from gen.render.engines.synth_common import HeldCache, finish, median_pitch, normalise_gain, sorted_notes, vel_gain
from gen.score import Note

# Drawbar footage -> harmonic ratio relative to the 8' fundamental.
FOOTAGE_RATIOS = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
FOLDBACK_HZ = 5900.0


def _wheel_freq(f: float) -> float:
    """Tonewheel frequency with the top-octave foldback."""
    while f > FOLDBACK_HZ:
        f *= 0.5
    return f


def render_voice(p: dict, pitch: int, vel: float, gate_s: float, perc: bool, sr: int, seed: int,
                 held: bool = False) -> np.ndarray:
    """One organ note (mono), sample 0 = onset; `held=True`: gate_s seconds
    of the held key only (HeldCache adds the release)."""
    rng = np.random.default_rng(seed)
    f0 = float(dsp.midi_to_hz(pitch))
    rel = float(p.get("release_s", 0.03))
    n = int(gate_s * sr) + 1 if held else int((gate_s + rel * 1.5 + 0.005) * sr) + 1
    t = np.arange(n) / sr
    y = np.zeros(n)
    bars = list(p.get("drawbars", [8, 8, 8, 0, 0, 0, 0, 0, 0]))
    pc = p.get("perc")
    if pc:
        bars[8] = 0  # percussion steals the 1' drawbar (as on a B-3)
    # Busbar contacts close a little apart (0..1.5 ms): part of the click.
    # The first contact closes exactly at the onset sample.
    ons = rng.uniform(0.0, 0.0015, 9)
    active = [k for k, lvl in enumerate(bars) if lvl > 0] or [2]
    ons -= ons[active].min()
    for k, lvl in enumerate(bars):
        if lvl <= 0:
            continue
        amp = 10.0 ** (-(8 - lvl) * 3.0 / 20.0)
        f = _wheel_freq(f0 * FOOTAGE_RATIOS[k])
        # Free-running tonewheel: phase depends on the wheel, not the key press.
        ph = (f * 0.6180339) % 1.0
        e = np.clip((t - ons[k]) / 0.001 + 0.05, 0.0, 1.0)
        y += amp * e * np.sin(2 * math.pi * (f * t + ph))
    if pc and perc:
        f = _wheel_freq(f0 * float(pc.get("harm", 3)))
        y += float(pc.get("level", 0.7)) * np.exp(-6.9 * t / float(pc.get("decay_s", 0.4))) * np.sin(2 * math.pi * f * t)
    click = float(p.get("click", 0.0))
    if click > 0:
        m = min(int(0.008 * sr), n)
        nz = rng.uniform(-1, 1, m) * np.exp(-t[:m] / 0.0015)
        nz = dsp.biquad(nz, "bp", 2500.0 + 2000.0 * rng.random(), sr, q=0.9)
        y[:m] += click * 2.0 * nz
    # Gate: release after the key goes up (short; a tonewheel stops fast).
    g = int(gate_s * sr)
    if g < n:
        y[g:] *= np.exp(-6.9 * (t[g:] - t[g]) / max(rel, 0.005))
    y *= vel_gain(vel, float(p.get("vel", {}).get("sens", 0.15)), 1.0)
    return dsp.fade_edges(y, sr, 0.0, 3.0)


def _perc_flags(notes: list[Note]) -> list[bool]:
    """Single-trigger percussion: True when no other key is held at the onset."""
    flags = []
    for i, nt in enumerate(notes):
        held = any(o.t < nt.t - 0.002 and o.t + o.dur > nt.t + 0.002 for o in notes[max(0, i - 16):i])
        flags.append(not held)
    return flags


def _post(mono: np.ndarray, p: dict, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Stem chain: overdrive -> tone low-pass -> rotary (or plain stereo)."""
    drv = float(p.get("drive", 0.0))
    if drv > 0:
        # Overdriven tube preamp in front of the rotary (level compensated).
        mono = dsp.saturate(mono, drv, p.get("drive_kind", "asym"))
        mono = dsp.onepole_hp(mono, 20.0, sr)
    tone = float(p.get("tone_hz", 0.0))
    if tone > 0:
        mono = dsp.biquad(mono, "lp", tone, sr, q=0.6)
    les = p.get("leslie")
    if les:
        return leslie(mono, sr, les.get("speed", "slow"), float(les.get("mix", 0.85)), rng)
    return np.stack([mono, mono], axis=1)


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render the dry stereo stem (ctx.n, 2) of an organ layer."""
    p = preset.get("params", {})
    sr = ctx.sr
    notes = sorted_notes(notes)
    if not notes:
        return np.zeros((ctx.n, 2))
    cache = HeldCache(lambda key, length: render_voice(p, key[0], key[1] / 4.0, length, key[2], sr,
                                                       key[0] * 7919 + key[1], held=True), sr)
    rel = max(float(p.get("release_s", 0.03)), 0.005)
    flags = _perc_flags(notes)
    ref_d = float(np.clip(np.median([nt.dur for nt in notes]), 0.05, 2.0))
    # The drive is level dependent: normalise the voice first, then the chain.
    g0 = normalise_gain(lambda: render_voice(p, median_pitch(notes), 1.0, ref_d, True, sr, 1))
    g1 = normalise_gain(lambda: _post(g0 * render_voice(p, median_pitch(notes), 1.0, ref_d, True, sr, 1), p, sr,
                                      ctx.child_rng("leslie")))

    def voice(nt: Note, i: int) -> np.ndarray:
        return cache.note((nt.pitch, int(round(nt.vel * 4)), flags[i]), max(nt.dur, 0.01), rel)
    mono = place_voices(notes, ctx, voice)[:, 0] * g0
    out = _post(mono, p, sr, ctx.child_rng("leslie")) * g1
    gain = g0 * g1
    ctx.info.update({"engine": "organ", "name": preset.get("name", ""), "gain": round(gain, 4),
                     "cached_voices": cache.renders, "perc_notes": int(sum(flags))})
    return finish(out, sr)
