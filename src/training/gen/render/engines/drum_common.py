"""Shared building blocks of the drum synth voices (engine "drum_synth").

Every voice function has the signature `voice(p: dict, h: Hit) -> ndarray`
and returns an un-normalised mono `(m,)` or stereo `(m, 2)` one-shot whose
sample 0 is the hit onset (the transient sits there). `finish` turns that
into a clean one-shot: no DC, no NaN, tail trimmed at -70 dB with a short
fade-out, peak normalised to 1 (the engine scales by velocity afterwards).

`Hit` carries everything that varies per rendered variant: brightness (from
velocity and tags), the round-robin RNG and the small round-robin pitch /
decay multipliers (like real round-robin samples of one drum).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from gen.render.dsp import biquad, onepole_hp, osc_polyblep


# ── Per-variant hit description ─────────────────────────────────────────────


@dataclass
class Hit:
    """One rendered drum variant."""

    sr: int
    b: float  # brightness 0.1..1.2 (velocity + ghost/accent tags)
    rng: np.random.Generator  # round-robin RNG (noise seeds, tiny jitter)
    pm: float = 1.0  # pitch multiplier (round-robin variation)
    dm: float = 1.0  # decay multiplier (round-robin variation)


# ── Small signal helpers ────────────────────────────────────────────────────


def n_for(decay_s: float, sr: int, extra_s: float = 0.02, max_s: float = 6.0) -> int:
    """Buffer length covering an exponential decay down to ~-70 dB."""
    return int(min(decay_s * 1.2 + extra_s, max_s) * sr) + 1


def tvec(n: int, sr: int) -> np.ndarray:
    """Time axis (s) of `n` samples."""
    return np.arange(n, dtype=np.float64) / sr


def env_exp(t: np.ndarray, decay_s: float) -> np.ndarray:
    """Exponential decay reaching -60 dB at `decay_s`."""
    return np.exp(-6.9 * t / max(decay_s, 1e-4))


def white(rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniform white noise in [-1, 1]."""
    return rng.uniform(-1.0, 1.0, n)


def sfilt(x: np.ndarray, fc: float, q: float, sr: int, mode: str = "lp", stages: int = 1) -> np.ndarray:
    """Static filter with the call signature of `dsp.svf` but RBJ biquads
    (scipy lfilter, much faster for fixed cutoffs). "bp" is scaled by `q` so
    its centre gain matches the SVF band output."""
    fc = min(max(float(fc), 10.0), 0.45 * sr)
    y = x
    for s in range(stages):
        qs = q if s == stages - 1 else 0.7071
        y = biquad(y, mode, fc, sr, max(qs, 0.3))
        if mode == "bp":
            y = y * qs
    return y


def bandnoise(rng: np.random.Generator, n: int, sr: int, hp: float = 0.0, lp: float = 0.0, q: float = 0.7071) -> np.ndarray:
    """White noise through an optional 12 dB high-pass and/or low-pass."""
    x = white(rng, n)
    if hp > 0:
        x = sfilt(x, hp, q, sr, "hp")
    if lp > 0:
        x = sfilt(x, lp, 0.7071, sr, "lp")
    return x


@nb.njit(cache=True)
def _modal_kernel(n: int, w: np.ndarray, r: np.ndarray, amps: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """Decaying sines via phasor rotation (no per-sample sin/exp)."""
    out = np.zeros(n)
    for k in range(w.shape[0]):
        cw, sw = math.cos(w[k]), math.sin(w[k])
        re, im = math.cos(phases[k]) * amps[k], math.sin(phases[k]) * amps[k]
        rk = r[k]
        for i in range(n):
            out[i] += im
            re, im = rk * (re * cw - im * sw), rk * (re * sw + im * cw)
            if abs(re) + abs(im) < 1e-9:
                break
    return out


def modal(t: np.ndarray, freqs, amps, decays, phases=None, sweep: float = 0.0, sweep_tau: float = 0.02) -> np.ndarray:
    """Sum of exponentially decaying sines (modal resonator bank).

    Each mode reaches -60 dB at its decay time. `sweep` > 0 bends every mode
    down from `f * (1 + sweep)` to `f` with time constant `sweep_tau`
    (membrane pitch drop of toms / snares / congas).
    """
    sr = 1.0 / (t[1] - t[0]) if t.shape[0] > 1 else 44100.0
    keep = [k for k, (f, a) in enumerate(zip(freqs, amps)) if f < 0.45 * sr and a != 0]
    f = np.array([freqs[k] for k in keep], dtype=np.float64)
    a = np.array([amps[k] for k in keep], dtype=np.float64)
    d = np.maximum(np.array([decays[k] for k in keep], dtype=np.float64), 1e-4)
    ph = np.zeros(len(keep)) if phases is None else np.array([phases[k] for k in keep], dtype=np.float64)
    if sweep <= 0:
        return _modal_kernel(t.shape[0], 2 * np.pi * f / sr, np.exp(-6.9 / (d * sr)), a, ph)
    out = np.zeros_like(t)
    bend = 1.0 + sweep * np.exp(-t / max(sweep_tau, 1e-4))
    base = 2 * np.pi * np.cumsum(bend) / sr
    for k in range(len(keep)):
        out += a[k] * np.exp(-6.9 * t / d[k]) * np.sin(f[k] * base + ph[k])
    return out


def metal(freqs, n: int, sr: int, rng: np.random.Generator, pw: float = 0.5) -> np.ndarray:
    """Cluster of band-limited square oscillators (808 hat / cowbell source)."""
    out = np.zeros(n)
    for f in freqs:
        out += osc_polyblep(np.full(n, float(f)), float(sr), 1, pw, float(rng.random()))
    return out / max(len(freqs), 1)


def click(rng: np.random.Generator, t: np.ndarray, sr: int, decay_s: float, hp: float = 1000.0, lp: float = 0.0) -> np.ndarray:
    """Very short filtered noise burst: stick / beater transient at sample 0."""
    n = t.shape[0]
    m = min(n, int(decay_s * 1.3 * sr) + 8)
    x = np.zeros(n)
    x[:m] = bandnoise(rng, m, sr, hp=hp, lp=lp) * env_exp(t[:m], decay_s)
    return x


def grains(rng: np.random.Generator, t: np.ndarray, count: int, spread_s: float, grain_s: float) -> np.ndarray:
    """Envelope made of `count` short decaying grains spread over `spread_s`
    (first grain at sample 0, strongest): shaker beads / tambourine jingles."""
    env = np.zeros_like(t)
    sr = 1.0 / (t[1] - t[0]) if t.shape[0] > 1 else 44100.0
    starts = np.concatenate([[0.0], np.sort(rng.uniform(0.0, spread_s, max(count - 1, 0)))])
    for j, s0 in enumerate(starts):
        i0 = int(s0 * sr)
        if i0 >= t.shape[0]:
            continue
        a = 1.0 if j == 0 else float(rng.uniform(0.25, 0.8)) * (1.0 - 0.6 * s0 / max(spread_s, 1e-3))
        tt = t[: t.shape[0] - i0]
        env[i0:] += a * np.exp(-6.9 * tt / grain_s)
    return env


def stereo_pair(mono_a: np.ndarray, mono_b: np.ndarray, width: float) -> np.ndarray:
    """Stereo from a common signal `a` plus a decorrelated twin `b` (`width` 0..1)."""
    w = float(np.clip(width, 0.0, 1.0)) * 0.5
    return np.stack([mono_a + w * (mono_b - mono_a), mono_a - w * (mono_b - mono_a)], axis=1)


# ── Finishing ────────────────────────────────────────────────────────────────


def choke_cuts(notes, sr: int, choke: bool) -> list[int | None]:
    """Per (time-sorted) note: samples until the next strictly later onset
    when `choke` is on, else None."""
    if not choke:
        return [None] * len(notes)
    on = np.array([int(round(nt.t * sr)) for nt in notes], dtype=np.int64)
    j = np.searchsorted(on, on, side="right")
    return [int(on[k] - on[i]) if k < len(on) else None for i, k in enumerate(j)]


def scaled_choked(buf: np.ndarray, g: float, cut: int | None, fade: int) -> np.ndarray:
    """`buf * g` as a new array; when `cut` (samples) falls inside the buffer
    the hit is choked there with a linear `fade` (mono-voice retrigger)."""
    if cut is None or cut >= buf.shape[0]:
        return buf * g
    m = min(cut + fade, buf.shape[0])
    out = buf[:m] * g
    if m > cut:
        w = np.linspace(1.0, 0.0, m - cut)
        out[cut:m] *= w if out.ndim == 1 else w[:, None]
    return out


def finish(x: np.ndarray, sr: int, hp_hz: float = 20.0, tail_db: float = -70.0, fade_ms: float = 8.0) -> np.ndarray:
    """DC-block, trim the tail below `tail_db` (re peak), fade out, peak -> 1."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if hp_hz > 0:
        x = onepole_hp(x, hp_hz, sr)
    mag = np.abs(x) if x.ndim == 1 else np.max(np.abs(x), axis=1)
    peak = float(mag.max()) if mag.size else 0.0
    if peak <= 1e-12:
        return np.zeros((1,) + x.shape[1:])
    above = np.nonzero(mag > peak * 10 ** (tail_db / 20.0))[0]
    fo = int(fade_ms * sr / 1000.0)
    end = min(x.shape[0], int(above[-1]) + 1 + fo)
    x = x[:end] / peak
    # Fade-out window: cosine over the last `fo` samples (ends at exactly 0).
    fo = min(fo, end)
    if fo > 1:
        w = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo))
        x[end - fo:] *= w if x.ndim == 1 else w[:, None]
    return x
