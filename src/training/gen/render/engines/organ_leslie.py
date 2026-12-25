"""Rotary speaker (Leslie-ish) for the organ engine.

The mono organ signal is split at ~800 Hz into a bass drum rotor and a
treble horn. Each rotor turns at its own speed (slow "chorale" or fast
"tremolo"; the horn reaches the target speed faster than the heavy drum).
Two virtual microphones (left / right, 90 degrees apart) each see
- amplitude modulation (the rotor points towards / away from the mic) and
- Doppler pitch modulation (a delay line modulated by the rotor position),
which gives the typical swirling stereo image.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from gen.render import dsp

# (slow Hz, fast Hz, AM depth, max delay excursion ms) of the two rotors.
HORN = (0.83, 6.8, 0.40, 0.55)
DRUM = (0.70, 5.9, 0.18, 0.30)
CROSSOVER_HZ = 800.0


@nb.njit(cache=True)
def _rotor(x: np.ndarray, rate: np.ndarray, sr: float, am: float, exc_ms: float, mic_offset: float,
           phase0: float) -> np.ndarray:
    """One rotor seen by one mic: AM + modulated fractional delay (linear interp)."""
    n = x.shape[0]
    out = np.zeros(n)
    size = 4096
    buf = np.zeros(size)
    # Delay swings 0 .. 2*exc samples (no fixed pre-delay: onsets stay on
    # their sample, the Doppler shift alone is what matters).
    exc = exc_ms * 1e-3 * sr
    base = exc
    ph = phase0
    w = 0
    for i in range(n):
        buf[w] = x[i]
        ang = 2.0 * math.pi * ph - mic_offset
        d = base + exc * math.sin(ang)
        rp = w - d
        if rp < 0.0:
            rp += size
        k = int(rp)
        f = rp - k
        a = buf[k % size]
        b = buf[(k + 1) % size]
        out[i] = (a + f * (b - a)) * (1.0 - am * 0.5 * (1.0 - math.cos(ang)))
        ph += rate[i] / sr
        if ph >= 1.0:
            ph -= 1.0
        w = (w + 1) % size
    return out


def _rate_curve(n: int, speed: str, slow: float, fast: float) -> np.ndarray:
    """Constant rotor speed for the layer (speed changes would be unlabelled
    events, so the layer keeps one speed)."""
    return np.full(n, fast if speed == "fast" else slow)


def leslie(x: np.ndarray, sr: int, speed: str, mix: float, rng: np.random.Generator) -> np.ndarray:
    """Mono organ (n,) -> stereo (n, 2) through a rotary speaker; `mix` 0..1
    blends the dry signal (centre) against the rotary sound."""
    # Linkwitz-Riley 4th-order crossover: lo + hi is an all-pass (flat level).
    lo = dsp.biquad(dsp.biquad(x, "lp", CROSSOVER_HZ, sr), "lp", CROSSOVER_HZ, sr)
    hi = dsp.biquad(dsp.biquad(x, "hp", CROSSOVER_HZ, sr), "hp", CROSSOVER_HZ, sr)
    out = np.zeros((x.shape[0], 2))
    for (slow, fast, am, exc), sig in ((HORN, hi), (DRUM, lo)):
        rate = _rate_curve(x.shape[0], speed, slow * (0.95 + 0.1 * rng.random()), fast * (0.95 + 0.1 * rng.random()))
        p0 = rng.random()
        for c, off in enumerate((0.0, 0.5 * math.pi)):
            out[:, c] += _rotor(np.ascontiguousarray(sig), rate, float(sr), am, exc, off, p0)
    # Dry (unrotated, centred) blend: some organ recordings keep a direct mic.
    return mix * out + (1.0 - mix) * x[:, None]
