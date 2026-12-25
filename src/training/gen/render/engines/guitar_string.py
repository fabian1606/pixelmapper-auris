"""Extended Karplus-Strong string model (one plucked guitar string note).

Loop: y[i] = exc[i] + g * A(z) * H(z) * y[i - N]
- N       integer delay line length
- H(z)    one-pole low-pass loss filter, DC gain 1: (1 - a) / (1 - a z^-1);
          its coefficient `a` sets how much faster the highs decay
- A(z)    first-order (Thiran-style) allpass (eta + z^-1) / (1 + eta z^-1)
          that supplies the fractional part of the loop delay
- g       loop gain setting the decay time of the fundamental

Tuning is exact at f0: the phase delays of H and A at f0 are solved
numerically (not the low-frequency approximation), so the measured pitch is
within a fraction of a cent. The excitation is a velocity-shaped noise burst
of one period with a pick-position comb; after the note's duration the loop
gain and brightness are lowered smoothly (finger damping), followed by a
short output fade, so notes end without clicks.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numba as nb
import numpy as np
from scipy import signal

from gen.render.dsp import DENORMAL

# Frequency at which the "high" decay time `t60_hi` is specified.
F_HI = 4000.0


# ── Kernel ───────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def _ks_kernel(exc: np.ndarray, n_out: int, n_del: int, eta: float, a_lp: float, g: float,
               damp_at: int, a_lp_d: float, g_d: float, sm: float) -> np.ndarray:
    """Run the KS loop for `n_out` samples; damping starts at `damp_at`.

    After `damp_at` the loss coefficient and loop gain glide (one-pole
    smoothing `sm` per sample) towards the damped values `a_lp_d`, `g_d`.
    """
    buf = np.zeros(n_del)
    out = np.empty(n_out)
    idx = 0
    lp = 0.0
    ap_x1 = 0.0
    ap_y1 = 0.0
    a = a_lp
    gg = g
    n_exc = exc.shape[0]
    for i in range(n_out):
        if i >= damp_at:
            a += sm * (a_lp_d - a)
            gg += sm * (g_d - gg)
        d = buf[idx]
        # Loss filter (one-pole LP, unity DC gain); offset avoids denormals.
        lp = (1.0 - a) * d + a * lp + DENORMAL
        # Fractional-delay allpass.
        ap = eta * lp + ap_x1 - eta * ap_y1
        ap_x1 = lp
        ap_y1 = ap
        y = gg * ap
        if i < n_exc:
            y += exc[i]
        buf[idx] = y
        idx += 1
        if idx >= n_del:
            idx = 0
        out[i] = y
    return out


# ── Filter design ────────────────────────────────────────────────────────────


def _lp_mag(a: float, w: float) -> float:
    """Magnitude of the one-pole loss filter at angular frequency w."""
    return (1.0 - a) / math.sqrt(1.0 - 2.0 * a * math.cos(w) + a * a)


def _lp_delay(a: float, w: float) -> float:
    """Phase delay (samples) of the one-pole loss filter at w."""
    return math.atan2(a * math.sin(w), 1.0 - a * math.cos(w)) / w


def _ap_delay(eta: float, w: float) -> float:
    """Phase delay (samples) of the first-order allpass at w."""
    num = complex(eta + math.cos(w), -math.sin(w))
    den = complex(1.0 + eta * math.cos(w), -eta * math.sin(w))
    ph = math.atan2(num.imag, num.real) - math.atan2(den.imag, den.real)
    while ph > 0.0:
        ph -= 2.0 * math.pi
    while ph <= -2.0 * math.pi:
        ph += 2.0 * math.pi
    return -ph / w


def _bisect(fn, lo: float, hi: float, target: float, decreasing: bool, iters: int = 50) -> float:
    """Solve fn(x) = target on [lo, hi] for a monotone fn by bisection."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        v = fn(mid)
        if (v > target) == decreasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=4096)
def design_string(f0: float, sr: int, t60: float, t60_hi: float) -> tuple[int, float, float, float]:
    """Loop parameters (n_del, eta, a_lp, g) for pitch f0 and decay times.

    `t60` is the -60 dB time of the fundamental, `t60_hi` that of partials
    around F_HI (clamped to what a one-pole loss filter can realise).
    """
    w0 = 2.0 * math.pi * f0 / sr
    period = sr / f0
    g0 = 10.0 ** (-3.0 / (f0 * max(t60, 1e-3)))  # per-period gain at f0
    fh = min(max(F_HI, 3.0 * f0), 0.45 * sr)
    wh = 2.0 * math.pi * fh / sr
    gh = 10.0 ** (-3.0 / (f0 * max(min(t60_hi, t60), 1e-3)))
    ratio = gh / g0
    if ratio >= 1.0:
        a = 0.0
    else:
        a = _bisect(lambda x: _lp_mag(x, wh) / _lp_mag(x, w0), 0.0, 0.95, ratio, decreasing=True)
    g = min(g0 / _lp_mag(a, w0), 0.99995)
    # Remaining delay after the loss filter: integer line + allpass in [0.5, 1.5).
    rest = period - _lp_delay(a, w0)
    n_del = int(math.floor(rest - 0.5))
    frac = rest - n_del
    eta = _bisect(lambda e: _ap_delay(e, w0), -0.95, 0.95, frac, decreasing=True)
    return max(n_del, 2), eta, a, g


# ── Note rendering ───────────────────────────────────────────────────────────


def make_excitation(n_del: int, sr: int, vel: float, hardness: float, pick_pos: float,
                    rng: np.random.Generator) -> np.ndarray:
    """One period of pick noise: pick-position comb + velocity-dependent LP.

    Harder picks and higher velocities give a brighter burst; a very short
    pick-click transient sits at sample 0 so the onset has energy at once.
    """
    x = rng.uniform(-1.0, 1.0, n_del)
    m = max(1, int(round(pick_pos * n_del)))
    if m < n_del:
        x[m:] -= x[:-m].copy()
    fc = 600.0 + 9000.0 * hardness * (0.25 + 0.75 * vel) ** 1.5
    a = math.exp(-2.0 * math.pi * min(fc, 0.45 * sr) / sr)
    x = signal.lfilter([1.0 - a], [1.0, -a], x)
    x -= x.mean()
    # Pick click: a few samples of the burst emphasised (brightness of the attack).
    k = min(n_del, max(2, int(0.0004 * sr)))
    x[:k] += hardness * vel * np.hanning(2 * k)[k:] * np.sign(x[0] if x[0] != 0 else 1.0)
    pk = np.max(np.abs(x))
    return x / pk if pk > 0 else x


def pluck(f0: float, sr: int, vel: float, dur_s: float, rng: np.random.Generator, *,
          t60: float, t60_hi: float, hardness: float, pick_pos: float, release_s: float,
          pickup_pos: float = 0.0, max_s: float = 8.0) -> np.ndarray:
    """Render one plucked note (mono, unnormalised), sample 0 = onset.

    The string rings freely for `dur_s`, is then damped (decay to -60 dB over
    `release_s`, darker) and faded over its last 4 ms. Rendering stops early
    once the free decay has reached about -70 dB.
    """
    n_del, eta, a, g = design_string(round(f0, 4), sr, round(t60, 4), round(t60_hi, 4))
    exc = make_excitation(n_del, sr, vel, hardness, pick_pos, rng)
    damp_at = int(round(min(dur_s, max_s) * sr))
    natural = int(1.15 * t60 * sr)
    rel_n = int(max(release_s, 0.01) * sr)
    n_out = max(min(damp_at + rel_n, natural), int(0.02 * sr))
    # Damped loop: T60 = release_s at f0, highs damped harder.
    _, _, a_d, g_d = design_string(round(f0, 4), sr, max(release_s, 0.01), max(release_s, 0.01) * 0.3)
    sm = 1.0 - math.exp(-1.0 / (0.004 * sr))
    y = _ks_kernel(exc, n_out, n_del, eta, a, g, damp_at, a_d, g_d, sm)
    if pickup_pos > 0.0:
        # Pickup position comb (electric guitars): difference of two taps.
        mp = max(1, int(round(pickup_pos * n_del)))
        y[mp:] -= 0.8 * y[:-mp].copy()
    fo = min(int(0.004 * sr), n_out // 2)
    y[n_out - fo:] *= np.linspace(1.0, 0.0, fo)
    return y
