"""Engine "fm": DX-style 4-operator phase-modulation synth.

Sounds: e-pianos (Rhodes-like tine + body, Wurli-like bark), bells, FM bass,
FM plucks / keys. Each operator is a sine with frequency `ratio * f0 +
detune_hz` and its own envelope; modulators' envelopes are modulation
indices (radians), carriers' envelopes are output levels.

Params schema (`preset["params"]`):
    ops       4 x {"ratio", "detune_hz", "level" (carrier level or peak index),
                   "a", "d", "s", "d2", "r" (see `op_env`), "vel" 0..1 (how much
                   velocity scales this op), "ks" (index/level change per octave
                   above C4, negative = darker high notes)}
    mods      [[dst, src], ...] op `src` modulates op `dst` (src > dst)
    carriers  [op, ...] ops summed to the output
    fb        [op, amount] self-feedback of one op (amount ~0..1.2)
    decay_ks  decay-time scaling per octave (e.g. -0.3: high notes decay faster)
    tremolo   {"rate", "depth"} stereo auto-pan (suitcase Rhodes), optional
    vel       {"sens", "curve"} level response
    mono_cut  true: each note cuts the previous (bass)
Anti-aliasing: every modulator's peak index is clamped so the sidebands of
its carrier stay below ~0.45 * sr (Carson's rule); feedback fades out on
high notes.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from gen.render import dsp
from gen.render.engines.base import RenderContext, bucket_vel, place_voices, vel_bucket
from gen.render.engines.synth_common import (HeldCache, finish, median_pitch, normalise_gain, place_mono,
                                             sorted_notes, vel_gain)
from gen.score import Note


@nb.njit(cache=True)
def fm_kernel(f0: float, sr: float, ratios: np.ndarray, det: np.ndarray, envs: np.ndarray,
              mods: np.ndarray, fb: np.ndarray, outw: np.ndarray) -> np.ndarray:
    """4-op PM synthesis; ops computed from 3 down to 0 so a modulator (higher
    index) is always ready before the op it modulates. `mods[k, j]` = 1 when
    op j modulates op k; `fb[k]` is op k's self-feedback (DX 2-sample average)."""
    n = envs.shape[1]
    out = np.zeros(n)
    ph = np.zeros(4)
    inc = np.empty(4)
    for k in range(4):
        inc[k] = (f0 * ratios[k] + det[k]) / sr
    y = np.zeros(4)
    y1 = np.zeros(4)
    for i in range(n):
        acc = 0.0
        for k in range(3, -1, -1):
            m = 0.0
            for j in range(k + 1, 4):
                if mods[k, j] != 0.0:
                    m += y[j]
            if fb[k] != 0.0:
                m += fb[k] * 0.5 * (y[k] + y1[k])
            y1[k] = y[k]
            y[k] = envs[k, i] * math.sin(2.0 * math.pi * ph[k] + m)
            ph[k] += inc[k]
            if ph[k] >= 1.0:
                ph[k] -= math.floor(ph[k])
            acc += outw[k] * y[k]
        out[i] = acc
    return out


def op_env(n: int, sr: int, a: float, d: float, s: float, d2: float, r: float, gate_s: float) -> np.ndarray:
    """Operator envelope: linear attack, fast decay (T60 `d`) to a part `s`
    that itself decays with T60 `d2` (0 = held), exponential release `r`
    after the gate. Continuous everywhere (no clicks)."""
    t = np.arange(n) / sr
    slow = np.exp(-6.9 * t / d2) if d2 > 0 else np.ones(n)
    e = (1.0 - s) * np.exp(-6.9 * t / max(d, 1e-3)) + s * slow
    if a > 0:
        e *= np.clip(t / a, 0.0, 1.0)
    g = int(gate_s * sr)
    if g < n:
        e[g:] *= np.exp(-6.9 * (t[g:] - t[g]) / max(r, 1e-3))
    return e


def release_s(p: dict) -> float:
    """Release time (s) of the carriers (the note's audible release)."""
    ops = p["ops"]
    return max(float(ops[c].get("r", 0.2)) for c in p.get("carriers", [0]))


def render_voice(p: dict, pitch: float, vel: float, gate_s: float, sr: int, held: bool = False) -> np.ndarray:
    """One FM note (mono), sample 0 = onset. `held=True`: only the first
    `gate_s` seconds of the held note (HeldCache adds the release)."""
    f0 = float(dsp.midi_to_hz(pitch))
    octs = math.log2(f0 / 261.63)
    ops = p["ops"]
    r_max = max(float(o.get("r", 0.2)) for o in ops)
    n = int(gate_s * sr) + 1 if held else int((gate_s + r_max + 0.01) * sr) + 1
    # Notes that decay away on their own (e-piano, bell) stop at -70 dB.
    dks = 2.0 ** (float(p.get("decay_ks", -0.25)) * octs)
    envs = np.zeros((4, n))
    ratios = np.zeros(4)
    det = np.zeros(4)
    mods = np.zeros((4, 4))
    for dst, src in p.get("mods", []):
        mods[dst, src] = 1.0
    outw = np.zeros(4)
    for c in p.get("carriers", [0]):
        outw[c] = 1.0
    for k, o in enumerate(ops[:4]):
        ratios[k] = float(o.get("ratio", 1.0))
        det[k] = float(o.get("detune_hz", 0.0))
        lvl = float(o.get("level", 0.0))
        if lvl <= 0:
            continue
        vs = float(o.get("vel", 0.5))
        lvl *= (1.0 - vs) + vs * vel
        lvl *= 2.0 ** (float(o.get("ks", 0.0)) * octs)
        if outw[k] == 0.0:
            # Modulator: clamp the index (Carson bandwidth below 0.45 sr).
            fm = f0 * ratios[k]
            fc = max((f0 * ratios[d] for d in range(4) if mods[d, k]), default=f0)
            lvl = min(lvl, max((0.45 * sr - fc) / max(fm, 1.0) - 1.0, 0.0))
        envs[k] = lvl * op_env(n, sr, max(float(o.get("a", 0.001)), 0.001), float(o.get("d", 0.5)) * dks,
                               float(o.get("s", 0.0)), float(o.get("d2", 0.0)) * dks, float(o.get("r", 0.2)), gate_s)
    fb = np.zeros(4)
    if p.get("fb"):
        k, amt = p["fb"]
        fb[int(k)] = float(amt) * min(1.0, 800.0 / f0)
    y = fm_kernel(f0, float(sr), ratios, det, envs, mods, fb, outw)
    vs = p.get("vel", {})
    y *= vel_gain(vel, float(vs.get("sens", 0.7)), float(vs.get("curve", 1.6)))
    return dsp.fade_edges(y, sr, 0.0, 3.0)


def _tremolo(out: np.ndarray, sr: int, rate: float, depth: float) -> np.ndarray:
    """Stereo auto-pan (suitcase-Rhodes tremolo) on the summed stem."""
    t = np.arange(out.shape[0]) / sr
    lfo = np.sin(2 * math.pi * rate * t)
    out[:, 0] *= 1.0 - depth * 0.5 * (1.0 + lfo)
    out[:, 1] *= 1.0 - depth * 0.5 * (1.0 - lfo)
    return out


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render the dry stereo stem (ctx.n, 2) of an FM layer."""
    p = preset.get("params", {})
    sr = ctx.sr
    out = np.zeros((ctx.n, 2))
    notes = sorted_notes(notes)
    if not notes:
        return out
    cache = HeldCache(lambda key, length: render_voice(p, key[0], bucket_vel(key[1]), length, sr, held=True), sr)
    rel = release_s(p)
    ref_d = float(np.clip(np.median([nt.dur for nt in notes]), 0.05, 2.0))
    gain = normalise_gain(lambda: render_voice(p, median_pitch(notes), 1.0, ref_d, sr))

    def voice(nt: Note, i: int = 0) -> np.ndarray:
        return cache.note((nt.pitch, vel_bucket(nt.vel)), max(nt.dur, 0.01), rel)
    if p.get("mono_cut", False):
        place_mono([int(round(nt.t * sr)) for nt in notes], [voice(nt) for nt in notes], ctx.n, out, sr)
    else:
        place_voices(notes, ctx, voice, out)
    out *= gain
    trem = p.get("tremolo")
    if trem and trem.get("depth", 0) > 0:
        out = _tremolo(out, sr, float(trem.get("rate", 4.0)), float(trem["depth"]))
    ctx.info.update({"engine": "fm", "name": preset.get("name", ""), "gain": round(gain, 4),
                     "cached_voices": cache.renders})
    return finish(out, sr)
