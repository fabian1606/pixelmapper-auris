"""Modal (additive) acoustic piano model used by the "piano" engine.

Physics-inspired, not physically simulated:
- partial k of a string sounds at f_k = k f0 sqrt(1 + B k^2) (stiff-string
  inharmonicity; B rises towards the treble, a bit in the low bass),
- 1 / 2 / 3 strings per note (bass / tenor / rest), detuned by a fraction of
  a cent to ~2 cents -> beating and the piano's double decay,
- hammer spectrum: strike position comb |sin(pi k beta)|, k^-0.7 slope and a
  velocity-dependent low-pass (louder = brighter),
- per-partial two-stage decay (prompt sound + aftersound); higher partials
  and higher notes decay faster,
- when the key is released, dampers shorten every partial's decay (higher
  partials faster); notes above F6 have no dampers.
The kernel renders all partial-strings with recursive sine rotation and
recursive exponential envelopes (cheap: ~4 multiply-adds per partial-sample)
and skips partials once they are below -80 dB.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

# Highest pitch with a damper (F6); higher strings ring on after release.
NO_DAMPER_FROM = 90
# Upper frequency limit of rendered partials.
F_MAX = 16000.0
MAX_PARTIALS = 48
# Partials up to this index get all strings (beating); above, one string.
MULTI_STRING_PARTIALS = 10


def inharmonicity(pitch: float, scale: float = 1.0) -> float:
    """Stiffness coefficient B: ~1e-4 around C3, rising to ~5e-3 at C7 and
    slightly in the wound bass strings."""
    if pitch >= 48:
        b = 1.1e-4 * 2.0 ** ((pitch - 48) / 12.0 * 1.35)
    else:
        b = 1.1e-4 * (1.0 + (48 - pitch) / 18.0)
    return b * scale


def n_strings(pitch: float) -> int:
    """Strings per note (unison choir): 1 in the low bass, 2 tenor, 3 above."""
    return 1 if pitch < 33 else (2 if pitch < 46 else 3)


def fundamental_t60(pitch: float, scale: float = 1.0) -> float:
    """T60 (s) of the fundamental's aftersound, fitted to a sampled Kawai
    grand: ~22 s low bass, ~15 s A#3, ~10 s A#4, ~7 s A#5, ~5 s A6."""
    return float(np.clip(20.0 * 2.0 ** (-(pitch - 50) / 12.0 * 0.55), 1.0, 22.0) * scale)


def partial_table(p: dict, pitch: float, vel: float, sr: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Frequencies, amplitudes, decays, string pans of all partial-strings."""
    f0 = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
    b = inharmonicity(pitch, float(p.get("b_scale", 1.0)))
    kmax = int(min(MAX_PARTIALS, max(1, F_MAX // f0)))
    k = np.arange(1, kmax + 1, dtype=np.float64)
    fk = k * f0 * np.sqrt(1.0 + b * k * k)
    keep = fk < min(F_MAX, 0.45 * sr)
    k, fk = k[keep], fk[keep]
    una = bool(p.get("una_corda", False))
    beta = float(p.get("strike", 1.0 / 8.0))
    comb = np.abs(np.sin(math.pi * k * beta)) ** 0.6 + 0.08
    bright = float(p.get("bright_hz", 1600.0)) * 2.0 ** (float(p.get("vel_oct", 1.8)) * (vel - 0.7))
    bright *= 0.6 if una else 1.0
    bright *= 1.0 + max(pitch - 60, 0) / 30.0  # treble hammers are harder / smaller
    amp = comb * k ** -1.0 / np.sqrt(1.0 + (fk / bright) ** 4)
    # Drop partials more than 60 dB below the strongest (inaudible, costly).
    keep = amp > amp.max() * 1e-3
    k, fk, amp = k[keep], fk[keep], amp[keep]
    t1 = fundamental_t60(pitch, float(p.get("decay_scale", 1.0)))
    # Upper partials decay faster than the fundamental (losses grow with frequency).
    tk = t1 / (1.0 + float(p.get("hf_damp", 0.6)) * ((fk - f0) / 1000.0) ** 1.2)
    tk = np.maximum(tk, 0.05)
    ns = n_strings(pitch) - (1 if una and n_strings(pitch) == 3 else 0)
    cents = float(p.get("unison_cents", 0.8))
    det = np.linspace(-1.0, 1.0, ns) * cents if ns > 1 else np.zeros(1)
    det = det + rng.normal(0.0, 0.15 * cents, ns)
    pans = np.linspace(-0.6, 0.6, ns) if ns > 1 else np.zeros(1)
    rows = []
    for i in range(len(k)):
        nstr = ns if k[i] <= MULTI_STRING_PARTIALS else 1
        for s in range(nstr):
            ratio = 2.0 ** (det[s] / 1200.0) if nstr > 1 else 1.0
            a = amp[i] / math.sqrt(nstr) * (1.0 + rng.normal(0.0, 0.1))
            rows.append((fk[i] * ratio, a, tk[i], pans[s] if nstr > 1 else 0.0, rng.random()))
    arr = np.asarray(rows, dtype=np.float64)
    return {"f": arr[:, 0], "a": np.abs(arr[:, 1]), "t60": arr[:, 2], "pan": arr[:, 3], "ph": arr[:, 4]}


@nb.njit(cache=True, fastmath=True)
def _partials_loop(c: np.ndarray, s: np.ndarray, re: np.ndarray, im: np.ndarray, ef: np.ndarray,
                   es: np.ndarray, df: np.ndarray, ds: np.ndarray, dr: np.ndarray, gl: np.ndarray,
                   gr: np.ndarray, floor: np.ndarray, gate: int, n: int) -> np.ndarray:
    """Sample-outer / partial-inner synthesis loop (SIMD-friendly, state in
    L1). Partials are sorted by decreasing decay time, so dead partials drop
    off the end of the active range."""
    out = np.zeros((n, 2))
    active = c.shape[0]
    for j in range(n):
        if j == gate:
            for i in range(active):
                df[i] *= dr[i]
                ds[i] *= dr[i]
        acc_l = 0.0
        acc_r = 0.0
        for i in range(active):
            v = (ef[i] + es[i]) * im[i]
            acc_l += gl[i] * v
            acc_r += gr[i] * v
            r2 = re[i] * c[i] - im[i] * s[i]
            im[i] = re[i] * s[i] + im[i] * c[i]
            re[i] = r2
            ef[i] *= df[i]
            es[i] *= ds[i]
        out[j, 0] = acc_l
        out[j, 1] = acc_r
        if (j & 1023) == 0:
            # Renormalise the phasors against drift; retire dead partials.
            for i in range(active):
                mag = math.sqrt(re[i] * re[i] + im[i] * im[i])
                re[i] /= mag
                im[i] /= mag
            while active > 0 and ef[active - 1] + es[active - 1] < floor[active - 1]:
                active -= 1
            if active == 0:
                break
    return out


def partials_kernel(f: np.ndarray, a: np.ndarray, t60: np.ndarray, pan: np.ndarray, ph: np.ndarray,
                    prompt_w: float, prompt_ratio: float, gate: int, t_rel: np.ndarray, n: int,
                    sr: float) -> np.ndarray:
    """Sum of damped partials -> stereo (n, 2).

    Each partial: a * (prompt_w * fast + (1 - prompt_w) * slow) envelope,
    fast/slow T60 = t60 * prompt_ratio / t60; from sample `gate` on both decay
    additionally with T60 `t_rel[i]` (dampers). Sine by complex rotation;
    a partial stops once it is 80 dB below its start level.
    """
    order = np.argsort(-t60, kind="stable")
    f, a, t60, pan, ph, t_rel = f[order], a[order], t60[order], pan[order], ph[order], t_rel[order]
    w = 2.0 * np.pi * f / sr
    p = (pan + 1.0) * 0.25 * np.pi
    return _partials_loop(np.cos(w), np.sin(w), np.cos(2 * np.pi * ph), np.sin(2 * np.pi * ph),
                          a * prompt_w, a * (1.0 - prompt_w), np.exp(-6.9 / (t60 * prompt_ratio * sr)),
                          np.exp(-6.9 / (t60 * sr)), np.exp(-6.9 / (t_rel * sr)), np.cos(p) * np.sqrt(2.0),
                          np.sin(p) * np.sqrt(2.0), a * 1e-4, int(gate), int(n))
