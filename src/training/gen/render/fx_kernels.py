"""Numba kernels of the time-based effects: compressor gain computer,
tempo-synced feedback delay, stereo chorus and an FDN reverb.

All kernels take/return float64 arrays; stereo is `(n, 2)`.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np


# ── Dynamics ─────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def comp_gain_db(level: np.ndarray, sr: float, thresh_db: float, ratio: float, knee_db: float,
                 attack_ms: float, release_ms: float) -> np.ndarray:
    """Feed-forward compressor: per-sample gain reduction in dB (<= 0).

    `level` is the detector input (e.g. max |x| over channels). The static
    curve has a soft knee; the gain is smoothed in the log domain with
    separate attack/release one-poles (branching smoother).
    """
    n = level.shape[0]
    out = np.empty(n)
    a_att = math.exp(-1.0 / (max(attack_ms, 0.05) * 1e-3 * sr))
    a_rel = math.exp(-1.0 / (max(release_ms, 1.0) * 1e-3 * sr))
    slope = 1.0 - 1.0 / ratio
    g = 0.0
    for i in range(n):
        x_db = 20.0 * math.log10(level[i] + 1e-9)
        over = x_db - thresh_db
        if over <= -knee_db / 2:
            target = 0.0
        elif over >= knee_db / 2:
            target = -slope * over
        else:
            z = over + knee_db / 2
            target = -slope * z * z / (2.0 * knee_db)
        # Lower (more reduction) = attack, back towards 0 = release.
        if target < g:
            g = a_att * g + (1.0 - a_att) * target
        else:
            g = a_rel * g + (1.0 - a_rel) * target
        out[i] = g
    return out


@nb.njit(cache=True)
def release_smooth_min(g: np.ndarray, sr: float, release_ms: float) -> np.ndarray:
    """Smooth a gain curve with instant attack and one-pole release; the
    output never exceeds the input (used by the limiter)."""
    n = g.shape[0]
    out = np.empty(n)
    a = math.exp(-1.0 / (max(release_ms, 1.0) * 1e-3 * sr))
    y = 1.0
    for i in range(n):
        y = a * y + (1.0 - a) * g[i]
        if g[i] < y:
            y = g[i]
        out[i] = y
    return out


# ── Delay ────────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def feedback_delay(x: np.ndarray, d: int, fb: float, lp_a: float, hp_a: float, pingpong: bool) -> np.ndarray:
    """Stereo feedback delay (wet only), `d` samples per repeat.

    Each pass through the loop is low-passed (one-pole, coefficient `lp_a`)
    and high-passed (`hp_a`), so repeats get darker and thinner. With
    `pingpong` the input is summed to mono and alternates L/R per repeat.
    """
    n = x.shape[0]
    out = np.zeros((n, 2))
    buf = np.zeros((d, 2))
    lp = np.zeros(2)
    hpz = np.zeros(2)
    w = 0
    for i in range(n):
        r0 = buf[w, 0]
        r1 = buf[w, 1]
        out[i, 0] = r0
        out[i, 1] = r1
        if pingpong:
            m = 0.5 * (x[i, 0] + x[i, 1])
            in0 = m + fb * r1
            in1 = fb * r0
        else:
            in0 = x[i, 0] + fb * r0
            in1 = x[i, 1] + fb * r1
        # Damping filters in the loop.
        lp[0] = lp_a * lp[0] + (1.0 - lp_a) * in0 + 1e-20
        lp[1] = lp_a * lp[1] + (1.0 - lp_a) * in1 + 1e-20
        hpz[0] = hp_a * hpz[0] + (1.0 - hp_a) * lp[0]
        hpz[1] = hp_a * hpz[1] + (1.0 - hp_a) * lp[1]
        buf[w, 0] = lp[0] - hpz[0]
        buf[w, 1] = lp[1] - hpz[1]
        w += 1
        if w >= d:
            w = 0
    return out


# ── Chorus ───────────────────────────────────────────────────────────────────


@nb.njit(cache=True)
def chorus(x: np.ndarray, sr: float, rate_hz: float, depth_ms: float, base_ms: float, phase: float) -> np.ndarray:
    """Stereo chorus (wet only): one modulated delay tap per channel, LFOs
    90 degrees apart, linear interpolation."""
    n = x.shape[0]
    size = int((base_ms + depth_ms) * 1e-3 * sr) + 4
    buf = np.zeros((size, 2))
    out = np.empty((n, 2))
    w = 0
    for i in range(n):
        buf[w, 0] = x[i, 0]
        buf[w, 1] = x[i, 1]
        for c in range(2):
            lfo = math.sin(2.0 * math.pi * rate_hz * i / sr + phase + c * 0.5 * math.pi)
            dl = (base_ms + depth_ms * 0.5 * (1.0 + lfo)) * 1e-3 * sr
            p = w - dl
            while p < 0:
                p += size
            k = int(p)
            f = p - k
            k2 = k + 1
            if k2 >= size:
                k2 = 0
            out[i, c] = buf[k, c] * (1.0 - f) + buf[k2, c] * f
        w += 1
        if w >= size:
            w = 0
    return out


# ── Reverb ───────────────────────────────────────────────────────────────────

# Delay lengths (samples at 44.1 kHz, size 1) of the 8 FDN lines and the
# 4 input diffusers; mutually prime-ish to avoid flutter.
_FDN_LEN = np.array([1031, 1327, 1523, 1801, 2063, 2399, 2707, 3089], dtype=np.int64)
_AP_LEN = np.array([142, 107, 379, 277], dtype=np.int64)


@nb.njit(cache=True)
def _fdn(x: np.ndarray, lens: np.ndarray, gains: np.ndarray, damp_a: float, ap_lens: np.ndarray,
         predelay: int) -> np.ndarray:
    """8-line feedback delay network (Hadamard mixing, one-pole damping per
    line) behind 4 series allpass diffusers; mono in, stereo out."""
    n = x.shape[0]
    out = np.zeros((n, 2))
    maxl = 0
    for L in lens:
        if L > maxl:
            maxl = L
    lines = np.zeros((8, maxl))
    widx = np.zeros(8, dtype=np.int64)
    lp = np.zeros(8)
    aps = np.zeros((4, 512))
    apw = np.zeros(4, dtype=np.int64)
    pd = np.zeros(max(predelay, 1))
    pdw = 0
    v = np.zeros(8)
    for i in range(n):
        # Pre-delay.
        s = x[i]
        if predelay > 0:
            ps = pd[pdw]
            pd[pdw] = s
            pdw = (pdw + 1) % predelay
            s = ps
        # Input diffusion (Schroeder allpasses, g = 0.7).
        for a in range(4):
            L = ap_lens[a]
            d = aps[a, apw[a]]
            u = s + 0.7 * d
            aps[a, apw[a]] = u
            s = d - 0.7 * u
            apw[a] = (apw[a] + 1) % L
        # Read lines, damp.
        for k in range(8):
            r = lines[k, widx[k]]
            lp[k] = damp_a * lp[k] + (1.0 - damp_a) * r + 1e-20
            v[k] = lp[k] * gains[k]
        # Fast Walsh-Hadamard transform (8 points), normalised.
        h = 1
        while h < 8:
            for j in range(0, 8, 2 * h):
                for q in range(j, j + h):
                    a0 = v[q]
                    b0 = v[q + h]
                    v[q] = a0 + b0
                    v[q + h] = a0 - b0
            h *= 2
        for k in range(8):
            v[k] *= 0.35355339059327373
        # Outputs: two decorrelated sign patterns of the line outputs.
        o0 = 0.0
        o1 = 0.0
        for k in range(8):
            r = lp[k]
            if k % 2 == 0:
                o0 += r
                o1 += r if k < 4 else -r
            else:
                o0 -= r if k < 4 else -r
                o1 += r
        out[i, 0] = o0 * 0.35
        out[i, 1] = o1 * 0.35
        # Write back with input injected (alternating signs).
        for k in range(8):
            inj = s if k % 2 == 0 else -s
            lines[k, widx[k]] = v[k] + inj
            widx[k] += 1
            if widx[k] >= lens[k]:
                widx[k] = 0
    return out


def fdn_reverb(x: np.ndarray, sr: int, decay_s: float, damp_hz: float, predelay_ms: float, size: float) -> np.ndarray:
    """Stereo reverb (wet only) of a stereo or mono input.

    `decay_s` is the RT60, `damp_hz` the loop low-pass, `size` 0..1 scales
    the line lengths (room -> hall). The early part is diffused so the tail
    starts smoothly instead of as discrete echoes.
    """
    mono = x.mean(axis=1) if x.ndim == 2 else x
    scale = (0.55 + 0.75 * size) * sr / 44100.0
    lens = np.maximum((_FDN_LEN * scale).astype(np.int64), 16)
    gains = np.power(10.0, -3.0 * lens / (max(decay_s, 0.1) * sr))
    damp_a = math.exp(-2 * math.pi * min(damp_hz, 0.45 * sr) / sr)
    ap = np.maximum((_AP_LEN * sr / 44100.0).astype(np.int64), 8)
    pre = int(predelay_ms * 1e-3 * sr)
    return _fdn(np.ascontiguousarray(mono, dtype=np.float64), lens, gains, damp_a, ap, pre)
