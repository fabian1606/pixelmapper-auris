"""Formant voice core: vowel tables, glottal source and cascade formant filter.

Source: Rosenberg glottal pulse (flow derivative, i.e. lip radiation already
included) with a polyBLEP correction at the closure discontinuity, so it is
band-limited enough for high soprano notes; open quotient `oq` and the
opening/closing ratio shape the spectral tilt. Aspiration noise is modulated
by the glottal flow (it is loudest while the glottis is open) and passes the
same formant cascade.

Filter: Klatt-style cascade of 5 second-order resonators (unity DC gain each),
coefficients per control frame (`HOP` samples) from per-frame formant
frequencies / bandwidths; the first formant is raised to stay above f0
(soprano formant tuning) so high notes don't lose their fundamental.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from gen.render.dsp import DENORMAL

HOP = 16  # control-rate hop (samples) for the formant coefficients

# ── Vowel tables (Hz) ────────────────────────────────────────────────────────
# Classic tenor / soprano formant tables (F1..F5, bandwidths); "@" is a
# neutral schwa, "m" a nasal hum approximation (low, wide formants).
_TENOR = {
    "a": ([650, 1080, 2650, 2900, 3250], [80, 90, 120, 130, 140]),
    "e": ([400, 1700, 2600, 3200, 3580], [70, 80, 100, 120, 120]),
    "i": ([290, 1870, 2800, 3250, 3540], [40, 90, 100, 120, 120]),
    "o": ([400, 800, 2600, 2800, 3000], [40, 80, 100, 120, 120]),
    "u": ([350, 600, 2700, 2900, 3300], [40, 60, 100, 120, 120]),
    "@": ([500, 1400, 2500, 3300, 3750], [70, 90, 120, 130, 140]),
    "m": ([250, 1100, 2300, 3000, 3600], [90, 250, 250, 250, 250]),
}
_SOPRANO = {
    "a": ([800, 1150, 2900, 3900, 4950], [80, 90, 120, 130, 140]),
    "e": ([350, 2000, 2800, 3600, 4950], [60, 100, 120, 150, 200]),
    "i": ([270, 2140, 2950, 3900, 4950], [60, 90, 100, 120, 120]),
    "o": ([450, 800, 2830, 3800, 4950], [70, 80, 100, 130, 135]),
    "u": ([325, 700, 2700, 3800, 4950], [50, 60, 170, 180, 200]),
    "@": ([550, 1600, 2850, 3850, 4950], [70, 90, 120, 140, 160]),
    "m": ([280, 1250, 2600, 3500, 4600], [90, 250, 250, 250, 250]),
}
VOWELS = tuple(_TENOR.keys())


def vowel_formants(vowel: str, voice: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Formant freqs/bandwidths for `vowel`; voice 0 = tenor .. 1 = soprano.

    `scale` multiplies the frequencies (vocal tract length: <1 deeper, >1
    smaller / "chipmunk").
    """
    ft, bt = _TENOR.get(vowel, _TENOR["@"])
    fs, bs = _SOPRANO.get(vowel, _SOPRANO["@"])
    f = (1 - voice) * np.asarray(ft, float) + voice * np.asarray(fs, float)
    b = (1 - voice) * np.asarray(bt, float) + voice * np.asarray(bs, float)
    return f * scale, b


# ── Kernel ───────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def _blep(t: float, dt: float) -> float:
    """PolyBLEP residual for a unit step at phase 0 (t in [0, 1))."""
    if t < dt:
        t = t / dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@nb.njit(cache=True)
def voice_kernel(f0: np.ndarray, amp: np.ndarray, breath: np.ndarray, noise: np.ndarray,
                 fr: np.ndarray, bw: np.ndarray, oq: float, tilt: float, sr: float) -> np.ndarray:
    """Glottal source + aspiration -> 5-formant cascade.

    f0/amp/breath/noise are per-sample; fr/bw are (n_frames, 5) per HOP.
    `tilt` (0..0.9) is an extra one-pole low-pass on the source (soft voice).
    """
    n = f0.shape[0]
    out = np.empty(n)
    tp = oq * 0.7  # opening phase length (fraction of the period)
    tn = oq * 0.3  # closing phase length
    jump = math.pi / (2.0 * tn)  # derivative jump at closure (back to 0)
    norm = 1.0 / jump
    ph = 0.0
    lp = 0.0
    y1 = np.zeros(5)
    y2 = np.zeros(5)
    ca = np.zeros(5)
    cb = np.zeros(5)
    cc = np.zeros(5)
    for i in range(n):
        if i % 16 == 0:
            k = i // 16
            for j in range(5):
                f = fr[k, j]
                if j == 0 and f < 1.05 * f0[i] + 30.0:
                    f = 1.05 * f0[i] + 30.0
                if f > 0.45 * sr:
                    f = 0.45 * sr
                r = math.exp(-math.pi * bw[k, j] / sr)
                cb[j] = 2.0 * r * math.cos(2.0 * math.pi * f / sr)
                cc[j] = -r * r
                ca[j] = 1.0 - cb[j] - cc[j]
        dt = f0[i] / sr
        # Rosenberg flow derivative and flow value.
        if ph < tp:
            dg = 0.5 * math.pi / tp * math.sin(math.pi * ph / tp)
            gl = 0.5 * (1.0 - math.cos(math.pi * ph / tp))
        elif ph < tp + tn:
            x = 0.5 * math.pi * (ph - tp) / tn
            dg = -jump * math.sin(x)
            gl = math.cos(x)
        else:
            dg = 0.0
            gl = 0.0
        # Band-limit the step back to 0 at closure (phase tp + tn).
        pc = ph - (tp + tn)
        if pc < 0.0:
            pc += 1.0
        dg += jump * _blep(pc, dt)
        src = dg * norm * (1.0 - breath[i]) + noise[i] * breath[i] * (0.35 + 0.65 * gl)
        lp = (1.0 - tilt) * src + tilt * lp + DENORMAL
        v = amp[i] * lp
        for j in range(5):
            yy = ca[j] * v + cb[j] * y1[j] + cc[j] * y2[j]
            y2[j] = y1[j]
            y1[j] = yy
            v = yy
        out[i] = v
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out
