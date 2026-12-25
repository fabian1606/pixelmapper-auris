"""Guitar body resonance and amp/cabinet chain (applied to the summed layer).

- `body_ir`     short synthetic acoustic-guitar body impulse response: a set
                of decaying low modes (air ~100 Hz, top plate ~200 Hz, ...)
                plus a dense decaying "wood" noise part; convolved with the
                string signal (all LTI, so per-layer == per-note).
- `amp_chain`   pre-EQ -> oversampled asymmetric tube-style waveshaper
                (causal min-phase upsampler, float32 inside; 4x distorted, 3x crunch,
                2x clean) ->
                DC block -> tone stack (bass / mid / treble) -> 4x12-like
                cabinet filter (HP ~80 Hz, low resonance, mid notch, presence
                peak, steep LP ~4-5.5 kHz). Returns stereo: the two channels
                use slightly different cabinet "mic" resonances.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from gen.render.dsp import biquad_coeffs, onepole_hp

# Pre-gain ranges by amp type are chosen in presets_misc; these are the
# waveshaper bias (asymmetry, even harmonics) and the oversampling factors.
AMP_BIAS = {"clean": 0.05, "crunch": 0.2, "distorted": 0.3}
AMP_OS = {"clean": 2, "crunch": 3, "distorted": 4}


# ── Acoustic body ────────────────────────────────────────────────────────────


def body_ir(sr: int, rng: np.random.Generator, size: float = 1.0, length_s: float = 0.12) -> np.ndarray:
    """Synthetic body IR: decaying modes + filtered decaying noise, unit energy.

    `size` scales all mode frequencies inversely (1 = dreadnought-like,
    >1 = bigger/darker, <1 = parlour/brighter).
    """
    n = int(length_s * sr)
    t = np.arange(n) / sr
    ir = np.zeros(n)
    ir[0] = 1.0  # direct part (string -> bridge)
    # (frequency Hz, decay s, gain) of the main low modes, randomised a little.
    modes = [(100.0, 0.06, 0.9), (190.0, 0.045, 1.0), (235.0, 0.04, 0.6), (390.0, 0.03, 0.45),
             (520.0, 0.025, 0.35), (700.0, 0.02, 0.25), (1000.0, 0.012, 0.2)]
    for f, d, gn in modes:
        f = f / size * (1.0 + 0.06 * rng.standard_normal())
        d = d * (0.8 + 0.4 * rng.random())
        ph = rng.uniform(0, 2 * np.pi)
        ir += gn * 0.08 * np.sin(2 * np.pi * f * t + ph) * np.exp(-t / d)
    # Dense high-frequency body response ("wood"), short decay.
    nz = signal.lfilter(*biquad_coeffs("bp", 2500.0 / size, sr, 0.5), rng.standard_normal(n))
    ir += 0.02 * nz * np.exp(-t / 0.008)
    # Gentle fade so the IR ends at zero.
    nf = n // 8
    ir[n - nf:] *= np.linspace(1.0, 0.0, nf)
    # Remove the IR's DC gain (decaying sines have some) with a short decaying
    # correction near t = 0, so the body never amplifies DC.
    corr = np.exp(-t / 0.002)
    ir -= np.sum(ir) / np.sum(corr) * corr
    return ir / math.sqrt(np.sum(ir ** 2))


def apply_body(x: np.ndarray, ir: np.ndarray, mix: float) -> np.ndarray:
    """Blend the dry (piezo-like) string signal with the body-convolved one."""
    wet = signal.oaconvolve(x, ir)[: x.shape[0]]
    return (1.0 - mix) * x + mix * wet


# ── Amp ──────────────────────────────────────────────────────────────────────


def _sos(kind: str, f: float, sr: int, q: float = 0.7071, g_db: float = 0.0) -> np.ndarray:
    """One RBJ biquad as a second-order section row."""
    b, a = biquad_coeffs(kind, f, sr, q, g_db)
    return np.concatenate([b, a])[None, :]


def _shape(x: np.ndarray, gain: float, bias: float) -> np.ndarray:
    """Asymmetric tanh tube-style transfer curve (zero at zero)."""
    return np.tanh(gain * x + bias) - math.tanh(bias)


_UP_FIR: dict[int, np.ndarray] = {}


def _up_fir(os_f: int) -> np.ndarray:
    """Causal minimum-phase interpolation FIR for `os_f`x upsampling (cached).

    Minimum phase instead of linear phase: a linear-phase interpolator
    pre-rings before every transient, and the drive gain would lift that
    pre-echo to audible levels before the note onset.
    """
    h = _UP_FIR.get(os_f)
    if h is None:
        lin = signal.firwin(32 * os_f + 1, 0.9 / os_f, window=("kaiser", 14.0))
        # The homomorphic method halves the dB response, so the prototype is
        # designed for ~-140 dB (kaiser 14) to keep ~-70 dB after conversion.
        h = signal.minimum_phase(lin, method="homomorphic")
        h = h / h.sum() * os_f
        _UP_FIR[os_f] = h
    return h


def drive_stage(x: np.ndarray, sr: int, amp: str, pre_gain_db: float) -> np.ndarray:
    """Oversampled waveshaper: up -> shape -> anti-alias LP -> down, DC-blocked."""
    os_f = AMP_OS.get(amp, 2)
    gain = 10.0 ** (pre_gain_db / 20.0)
    # float32 in the oversampled domain halves time and memory (ample precision).
    up = signal.upfirdn(_up_fir(os_f).astype(np.float32), x.astype(np.float32), up=os_f)[: x.shape[0] * os_f]
    y = _shape(up, np.float32(gain), np.float32(AMP_BIAS.get(amp, 0.1)))
    y = signal.resample_poly(y, 1, os_f)[: x.shape[0]].astype(np.float64)
    # Level compensation (soft: keeps the clean amp near unity gain).
    y /= max(math.tanh(gain * 0.5) * 2.0, 1e-6) if gain > 1.0 else 1.0
    return onepole_hp(y, 15.0, sr)


def pre_eq(x: np.ndarray, sr: int, amp: str, mid_hump_db: float) -> np.ndarray:
    """Input conditioning: tighten lows and add a mid hump before high gain."""
    if amp == "clean":
        return x
    sos = np.vstack([_sos("hp", 110.0 if amp == "distorted" else 80.0, sr, 0.7),
                     _sos("peak", 800.0, sr, 0.8, mid_hump_db),
                     _sos("lp", 6500.0, sr, 0.7)])
    return signal.sosfilt(sos, x)


def tone_stack(x: np.ndarray, sr: int, bass_db: float, mid_db: float, treble_db: float) -> np.ndarray:
    """Three-band tone stack: low shelf 200 Hz, mid peak 700 Hz, high shelf 2.5 kHz."""
    sos = np.vstack([_sos("lowshelf", 200.0, sr, 0.7, bass_db), _sos("peak", 700.0, sr, 0.6, mid_db),
                     _sos("highshelf", 2500.0, sr, 0.7, treble_db)])
    return signal.sosfilt(sos, x)


def cab_sos(sr: int, lp_hz: float, shift: float) -> np.ndarray:
    """4x12-like cabinet: HP, low resonance, mid notch, presence peak, steep LP.

    `shift` (~0.92..1.08) detunes the resonances (different mic position).
    """
    return np.vstack([
        _sos("hp", 80.0, sr, 0.8),
        _sos("peak", 115.0 * shift, sr, 1.4, 3.0),
        _sos("peak", 480.0 * shift, sr, 1.2, -4.0),
        _sos("peak", 2300.0 * shift, sr, 1.8, 4.0),
        _sos("peak", 3600.0 * shift, sr, 3.0, -3.0),
        _sos("lp", lp_hz * shift, sr, 0.8),
        _sos("lp", lp_hz * 1.3 * shift, sr, 0.6),
    ])


def amp_chain(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    """Full amp + cab for amp type p["amp"] in clean/crunch/distorted -> (n, 2)."""
    amp = p.get("amp", "clean")
    y = pre_eq(x, sr, amp, p.get("mid_hump_db", 4.0))
    y = drive_stage(y, sr, amp, p.get("pre_gain_db", 3.0))
    y = tone_stack(y, sr, p.get("bass_db", 0.0), p.get("mid_db", 0.0), p.get("treble_db", 0.0))
    spread = p.get("cab_spread", 0.04)
    lp = p.get("cab_lp_hz", 4800.0)
    left = signal.sosfilt(cab_sos(sr, lp, 1.0 - spread), y)
    right = signal.sosfilt(cab_sos(sr, lp, 1.0 + spread), y)
    return np.stack([left, right], axis=1)
