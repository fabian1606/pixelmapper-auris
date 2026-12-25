"""Band-limited oscillator kernels for the subtractive engine (numba).

All oscillators take a per-sample base frequency array (glide / vibrato are
baked into it) and use PolyBLEP residuals (`dsp._polyblep`) at every
discontinuity, so saws and pulses stay alias-free up to high notes.

- `stack_osc`: N detuned copies of one waveform (saw / pulse with PWM /
  triangle / sine), each with its own pan -> stereo (n, 2). One voice of N
  covers plain oscillators (N = 1), unison and the supersaw (N = 5..9).
- `supersaw_offsets`: JP-8000-like detune spread of N saws.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from gen.render.dsp import _polyblep

# Waveform codes of `stack_osc`.
SHAPES = {"saw": 0, "pulse": 1, "square": 1, "tri": 2, "sine": 3}


@nb.njit(cache=True)
def stack_osc(freq: np.ndarray, sr: float, shape: int, ratios: np.ndarray, pans: np.ndarray,
              phases: np.ndarray, pw: float, pwm_depth: float, pwm_rate: float) -> np.ndarray:
    """Sum of len(ratios) oscillators at `freq * ratios[k]`, panned by `pans`.

    shape: 0 saw, 1 pulse (width `pw`, PWM by a sine LFO of `pwm_rate` Hz and
    depth `pwm_depth`), 2 triangle (PolyBLAMP-free leaky integrated pulse), 3 sine.
    Each copy is scaled by 1/sqrt(N) so stacks keep roughly the same loudness.
    Returns stereo (n, 2) with equal-power pans in -1..1.
    """
    n = freq.shape[0]
    k_n = ratios.shape[0]
    out = np.zeros((n, 2))
    norm = 1.0 / math.sqrt(k_n)
    for k in range(k_n):
        p = (pans[k] + 1.0) * 0.25 * math.pi
        gl = math.cos(p) * math.sqrt(2.0) * norm
        gr = math.sin(p) * math.sqrt(2.0) * norm
        ph = phases[k] % 1.0
        # Triangle integrator starts on the ideal triangle value at this
        # phase (square width 0.5), so there is no DC transient.
        tri = -1.0 + 4.0 * ph if ph < 0.5 else 3.0 - 4.0 * ph
        r = ratios[k]
        lfo_ph = phases[k] * 0.37
        for i in range(n):
            dt = freq[i] * r / sr
            if dt > 0.49:
                dt = 0.49
            if dt < 0.0:
                dt = 0.0
            if shape == 0:
                v = 2.0 * ph - 1.0 - _polyblep(ph, dt)
            elif shape == 3:
                v = math.sin(2.0 * math.pi * ph)
            else:
                w = pw
                if shape == 2:
                    # Triangle = integrated symmetric square (no DC drift).
                    w = 0.5
                elif pwm_depth > 0.0:
                    w = pw + pwm_depth * math.sin(2.0 * math.pi * lfo_ph)
                    lfo_ph += pwm_rate / sr
                    if w < 0.05:
                        w = 0.05
                    elif w > 0.95:
                        w = 0.95
                v = 1.0 if ph < w else -1.0
                v += _polyblep(ph, dt)
                p2 = ph - w
                if p2 < 0.0:
                    p2 += 1.0
                v -= _polyblep(p2, dt)
                if shape == 2:
                    # Leaky integration of the band-limited square -> triangle.
                    tri = dt * 4.0 * v + 0.9995 * tri
                    v = tri
            out[i, 0] += gl * v
            out[i, 1] += gr * v
            ph += dt
            if ph >= 1.0:
                ph -= 1.0
    return out


def supersaw_offsets(n_saw: int, detune_semi: float) -> np.ndarray:
    """Frequency ratios of `n_saw` detuned saws (JP-8000-style uneven spread).

    The outer saws are detuned by +-detune_semi semitones; inner ones are
    pulled towards the centre slightly unevenly so the beating is less regular.
    """
    x = np.linspace(-1.0, 1.0, n_saw)
    # Uneven spread: slight cubic warp, never two identical ratios.
    x = 0.75 * x + 0.25 * x ** 3
    if n_saw % 2 == 1:
        x[n_saw // 2] = 0.0
    return np.power(2.0, x * detune_semi / 12.0)


def spread_pans(n_osc: int, spread: float) -> np.ndarray:
    """Alternating left/right pans for a stack (centre copy stays centred)."""
    if n_osc == 1:
        return np.zeros(1)
    x = np.linspace(-spread, spread, n_osc)
    # Interleave so neighbouring detunes land on opposite sides.
    order = np.argsort(np.abs(np.linspace(-1, 1, n_osc)) + 1e-3 * np.arange(n_osc))
    pans = np.empty(n_osc)
    for j, idx in enumerate(order):
        pans[idx] = x[idx] if j % 2 == 0 else -x[idx]
    return pans


def white_noise(n: int, seed: int) -> np.ndarray:
    """Deterministic white noise in -1..1 (mono)."""
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)
