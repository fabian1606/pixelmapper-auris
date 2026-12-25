"""Shared DSP building blocks for the renderer (pure numpy/scipy + numba).

Everything here works on float64 numpy arrays; mono signals are 1-D `(n,)`,
stereo signals are `(n, 2)`. Recursive per-sample kernels are numba-jitted
(`cache=True`, so the first import compiles once per machine).

Contents
- level helpers: `db_to_amp`, `amp_to_db`
- envelopes: `adsr`, `exp_decay`, `fade_edges`
- band-limited oscillators: `osc_polyblep` (saw / square-pulse / triangle,
  per-sample frequency), `sine_phase`
- filters: `svf` (time-varying Simper/Cytomic TPT state-variable filter,
  LP/BP/HP), `biquad_coeffs` + `biquad` (RBJ cookbook, static), `onepole_lp`
- non-linearities: `saturate` (tanh / asymmetric / fold)
- stereo: `pan_gains`, `to_stereo`
- resampling: `resample_hermite` (pitch shift by ratio, anti-aliased)
- automation: `curve_to_samples` (piecewise-linear breakpoints -> per-sample)
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy import signal

# Tiny offset added in recursive filters so they never run into denormals.
DENORMAL = 1e-20


# ── Level helpers ────────────────────────────────────────────────────────────


def db_to_amp(db):
    """dB -> linear amplitude (works on scalars and arrays)."""
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 20.0)


def amp_to_db(a, floor: float = 1e-12):
    """Linear amplitude -> dB (floored to avoid log(0))."""
    return 20.0 * np.log10(np.maximum(np.abs(np.asarray(a, dtype=np.float64)), floor))


# ── Envelopes ────────────────────────────────────────────────────────────────


def adsr(n: int, sr: int, a: float, d: float, s: float, r: float, gate_s: float, curve: float = 4.0) -> np.ndarray:
    """ADSR envelope of `n` samples.

    Attack is linear (`a` seconds, >= 0; 0 = instant), decay is exponential-ish
    towards the sustain level `s` with time constant-ish `d`, the release
    starts at `gate_s` and falls exponentially over `r` seconds (reaches ~-60 dB).
    `curve` shapes the decay/release (higher = faster initial fall).
    """
    t = np.arange(n, dtype=np.float64) / sr
    env = np.empty(n, dtype=np.float64)
    a = max(a, 0.0)
    # Attack + decay/sustain part (valid for t < gate).
    if a > 0:
        att = np.clip(t / a, 0.0, 1.0)
    else:
        att = np.ones(n)
    td = np.maximum(t - a, 0.0)
    dec = s + (1.0 - s) * np.exp(-curve * td / max(d, 1e-4))
    env[:] = np.where(t < a, att, dec)
    # Release: from the level at gate time, exponential fall over r seconds.
    g = int(round(gate_s * sr))
    if g < n:
        lvl = env[g] if g >= 0 else 0.0
        tr = (np.arange(n - g, dtype=np.float64)) / sr
        env[g:] = lvl * np.exp(-6.9 * tr / max(r, 1e-3))
    return env


def exp_decay(n: int, sr: int, decay_s: float) -> np.ndarray:
    """Exponential decay reaching -60 dB after `decay_s` seconds."""
    t = np.arange(n, dtype=np.float64) / sr
    return np.exp(-6.9 * t / max(decay_s, 1e-4))


def fade_edges(x: np.ndarray, sr: int, fade_in_ms: float = 0.0, fade_out_ms: float = 5.0) -> np.ndarray:
    """Apply short linear fades in place (click-free starts / ends); returns x."""
    n = x.shape[0]
    fi = min(int(fade_in_ms * sr / 1000.0), n)
    fo = min(int(fade_out_ms * sr / 1000.0), n)
    if fi > 0:
        w = np.linspace(0.0, 1.0, fi, endpoint=False)
        x[:fi] *= w if x.ndim == 1 else w[:, None]
    if fo > 0:
        w = np.linspace(1.0, 0.0, fo)
        x[n - fo:] *= w if x.ndim == 1 else w[:, None]
    return x


# ── Oscillators ──────────────────────────────────────────────────────────────


@nb.njit(cache=True, fastmath=False)
def _polyblep(t: float, dt: float) -> float:
    """PolyBLEP residual for a discontinuity at phase 0 (t in [0,1))."""
    if t < dt:
        t = t / dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@nb.njit(cache=True)
def osc_polyblep(freq: np.ndarray, sr: float, shape: int, pw: float, phase0: float) -> np.ndarray:
    """Band-limited oscillator with per-sample frequency `freq` (Hz).

    shape: 0 = saw, 1 = pulse/square (pulse width `pw` 0.05..0.95),
    2 = triangle (leaky-integrated square), 3 = sine.
    """
    n = freq.shape[0]
    out = np.empty(n)
    ph = phase0 % 1.0
    # Triangle integrator starts at the bottom of its swing (no DC offset).
    tri = -1.0
    for i in range(n):
        dt = freq[i] / sr
        if dt > 0.49:
            dt = 0.49
        if shape == 0:
            v = 2.0 * ph - 1.0
            v -= _polyblep(ph, dt)
        elif shape == 3:
            v = math.sin(2.0 * math.pi * ph)
        else:
            v = 1.0 if ph < pw else -1.0
            v += _polyblep(ph, dt)
            p2 = ph - pw
            if p2 < 0.0:
                p2 += 1.0
            v -= _polyblep(p2, dt)
            if shape == 2:
                # Leaky integration of the band-limited square -> triangle.
                tri = dt * 4.0 * v + (1.0 - 0.0005) * tri
                v = tri
        out[i] = v
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


def sine_phase(freq: np.ndarray, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Phase (radians) of a sine with per-sample frequency `freq` (Hz)."""
    return phase0 + 2.0 * np.pi * np.cumsum(freq) / sr


# ── Filters ──────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def _svf_kernel(x: np.ndarray, fc: np.ndarray, q: np.ndarray, sr: float, mode: int) -> np.ndarray:
    """Simper TPT state-variable filter, per-sample cutoff/Q (mono)."""
    n = x.shape[0]
    out = np.empty(n)
    ic1 = 0.0
    ic2 = 0.0
    for i in range(n):
        f = fc[i]
        if f > 0.45 * sr:
            f = 0.45 * sr
        if f < 10.0:
            f = 10.0
        g = math.tan(math.pi * f / sr)
        k = 1.0 / max(q[i], 0.5)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1 + 1e-20
        ic2 = 2.0 * v2 - ic2 + 1e-20
        if mode == 0:
            out[i] = v2
        elif mode == 1:
            out[i] = v1
        else:
            out[i] = x[i] - k * v1 - v2
    return out


def svf(x: np.ndarray, fc, q, sr: int, mode: str = "lp", stages: int = 1) -> np.ndarray:
    """Time-varying state-variable filter.

    `fc` / `q` are scalars or per-sample arrays; `mode` is "lp", "bp" or "hp";
    `stages` cascades the filter (2 = 24 dB/oct). Works on mono or stereo.
    """
    m = {"lp": 0, "bp": 1, "hp": 2}[mode]
    n = x.shape[0]
    fc_a = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n,)).copy()
    q_a = np.broadcast_to(np.asarray(q, dtype=np.float64), (n,)).copy()
    if x.ndim == 2:
        return np.stack([svf(x[:, c], fc_a, q_a, sr, mode, stages) for c in range(x.shape[1])], axis=1)
    y = np.ascontiguousarray(x, dtype=np.float64)
    for s in range(stages):
        # Only the last stage carries the resonance (classic 4-pole feel).
        qs = q_a if s == stages - 1 else np.full(n, 0.7071)
        y = _svf_kernel(y, fc_a, qs, float(sr), m)
    return y


def biquad_coeffs(kind: str, f: float, sr: int, q: float = 0.7071, g_db: float = 0.0):
    """RBJ cookbook biquad (b, a). kind: lp, hp, bp, peak, lowshelf, highshelf."""
    f = min(max(f, 5.0), 0.45 * sr)
    A = 10 ** (g_db / 40.0)
    w0 = 2 * np.pi * f / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "lp":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "hp":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bp":
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * np.sqrt(A) * alpha
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
            a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
            a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b = np.asarray(b) / a[0]
    a = np.asarray(a) / a[0]
    return b, a


@nb.njit(cache=True)
def _sos_kernel(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Cascade of biquad sections (rows b0 b1 b2 a0 a1 a2, a0 = 1), transposed
    direct form II, on a contiguous 2-D array (n, channels) in one pass."""
    n, ch = x.shape
    k = sos.shape[0]
    z1 = np.zeros((k, ch))
    z2 = np.zeros((k, ch))
    out = np.empty_like(x)
    for i in range(n):
        for c in range(ch):
            v = x[i, c]
            for s in range(k):
                y = sos[s, 0] * v + z1[s, c]
                z1v = sos[s, 1] * v - sos[s, 4] * y + z2[s, c]
                z2v = sos[s, 2] * v - sos[s, 5] * y
                # Flush tiny states to exact zero (no denormals, silence stays 0).
                z1[s, c] = z1v if abs(z1v) > 1e-25 else 0.0
                z2[s, c] = z2v if abs(z2v) > 1e-25 else 0.0
                v = y
            out[i, c] = v
    return out


def sos_apply(x: np.ndarray, sos) -> np.ndarray:
    """Apply a cascade of biquad sections (k, 6) along axis 0 (mono or
    stereo) in a single numba pass; the input is not modified."""
    sos = np.ascontiguousarray(np.atleast_2d(np.asarray(sos, dtype=np.float64)))
    if sos.shape[0] == 0:
        return x.copy()
    x2 = np.ascontiguousarray(x if x.ndim == 2 else x[:, None], dtype=np.float64)
    y = _sos_kernel(x2, sos)
    return y if x.ndim == 2 else y[:, 0]


def biquad_section(kind: str, f: float, sr: int, q: float = 0.7071, g_db: float = 0.0) -> np.ndarray:
    """One RBJ biquad as an SOS row [b0 b1 b2 1 a1 a2]."""
    b, a = biquad_coeffs(kind, f, sr, q, g_db)
    return np.concatenate([b, a])


def biquad(x: np.ndarray, kind: str, f: float, sr: int, q: float = 0.7071, g_db: float = 0.0) -> np.ndarray:
    """Apply one static RBJ biquad along axis 0 (mono or stereo)."""
    return sos_apply(x, biquad_section(kind, f, sr, q, g_db))


def onepole_section(fc: float, sr: int, highpass: bool = False) -> np.ndarray:
    """One-pole low-/high-pass (6 dB/oct) as an SOS row."""
    a = math.exp(-2 * math.pi * min(fc, 0.45 * sr) / sr)
    if highpass:
        # y = x - lp(x): H = 1 - (1-a)/(1-a z^-1) = a (1 - z^-1) / (1 - a z^-1)
        return np.array([a, -a, 0.0, 1.0, -a, 0.0])
    return np.array([1 - a, 0.0, 0.0, 1.0, -a, 0.0])


def onepole_lp(x: np.ndarray, fc: float, sr: int) -> np.ndarray:
    """Static one-pole low-pass (6 dB/oct) along axis 0."""
    return sos_apply(x, onepole_section(fc, sr))


def onepole_hp(x: np.ndarray, fc: float, sr: int) -> np.ndarray:
    """Static one-pole high-pass (6 dB/oct), also used as DC blocker."""
    return sos_apply(x, onepole_section(fc, sr, highpass=True))


# ── Non-linearities ──────────────────────────────────────────────────────────


def saturate(x: np.ndarray, amount, kind: str = "tanh") -> np.ndarray:
    """Level-compensated saturation; `amount` 0..1 (scalar or per-sample array).

    kind: "tanh" (symmetric, odd harmonics), "asym" (tube-ish, even harmonics,
    DC removed by the caller's high-pass), "fold" (soft wave folder).
    """
    amt = np.asarray(amount, dtype=np.float64)
    if x.ndim == 2 and amt.ndim == 1:
        amt = amt[:, None]
    k = 1.0 + 15.0 * amt ** 1.5  # pre-gain 1..16
    if kind == "asym":
        y = np.tanh(k * x + 0.2 * amt) - np.tanh(0.2 * amt)
    elif kind == "fold":
        y = np.sin(np.clip(k * x, -np.pi, np.pi) * 0.5 * np.pi / 1.6)
    else:
        y = np.tanh(k * x)
    # Compensate the level roughly so the drive knob does not act as gain.
    comp = 1.0 / np.tanh(np.maximum(k, 1.0001) * 0.5) * 0.5
    return np.where(amt > 1e-4, y * comp, x)


# ── Stereo ───────────────────────────────────────────────────────────────────


def pan_gains(pan):
    """Equal-power pan law; pan -1..1 (scalar or array) -> (gl, gr)."""
    p = (np.clip(np.asarray(pan, dtype=np.float64), -1, 1) + 1.0) * 0.25 * np.pi
    return np.cos(p) * math.sqrt(2.0), np.sin(p) * math.sqrt(2.0)


def peak_env(x: np.ndarray) -> np.ndarray:
    """Per-sample max |x| over channels (fast path for stereo)."""
    if x.ndim == 1:
        return np.abs(x)
    return np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))


def to_stereo(x: np.ndarray) -> np.ndarray:
    """Mono (n,) -> stereo (n,2) by duplication; stereo passes through."""
    if x.ndim == 2:
        return x
    return np.stack([x, x], axis=1)


# ── Resampling ───────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def _hermite(x: np.ndarray, ratio: float, n_out: int) -> np.ndarray:
    """4-point Hermite interpolation reading `x` at positions i*ratio."""
    out = np.zeros(n_out)
    n = x.shape[0]
    for i in range(n_out):
        p = i * ratio
        k = int(p)
        f = p - k
        if k + 2 >= n:
            break
        xm1 = x[k - 1] if k >= 1 else x[0]
        x0 = x[k]
        x1 = x[k + 1]
        x2 = x[k + 2]
        c1 = 0.5 * (x1 - xm1)
        c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
        c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
        out[i] = ((c3 * f + c2) * f + c1) * f + x0
    return out


def resample_hermite(x: np.ndarray, ratio: float, sr: int) -> np.ndarray:
    """Pitch-shift by playback-rate `ratio` (2.0 = one octave up, shorter).

    When reading faster than 1x, the input is low-passed first so no content
    above the new Nyquist folds back. Sample 0 stays sample 0 (transient kept).
    """
    if abs(ratio - 1.0) < 1e-6:
        return x.copy()
    src = x
    if ratio > 1.0:
        src = svf(x, 0.45 * sr / ratio, 0.7071, sr, "lp", stages=2)
    n_out = max(int((x.shape[0] - 3) / ratio), 1)
    if src.ndim == 2:
        return np.stack([_hermite(np.ascontiguousarray(src[:, c]), ratio, n_out) for c in range(src.shape[1])], axis=1)
    return _hermite(np.ascontiguousarray(src), ratio, n_out)


# ── Automation ───────────────────────────────────────────────────────────────


def curve_to_samples(points, n: int, sr: int, default: float = 0.0, start: int = 0) -> np.ndarray:
    """Piecewise-linear breakpoints [(t, v), ...] -> per-sample array of n.

    Held constant before the first and after the last point (score.py
    convention); an empty list gives the constant `default`. `start` is the
    absolute sample index of the first returned sample.
    """
    if not points:
        return np.full(n, float(default))
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    order = np.argsort(pts[:, 0], kind="stable")
    pts = pts[order]
    t = np.arange(start, start + n, dtype=np.float64) / sr
    return np.interp(t, pts[:, 0], pts[:, 1])


def midi_to_hz(p) -> np.ndarray | float:
    """MIDI pitch -> frequency in Hz (A4 = 69 = 440 Hz)."""
    return 440.0 * np.power(2.0, (np.asarray(p, dtype=np.float64) - 69.0) / 12.0)
