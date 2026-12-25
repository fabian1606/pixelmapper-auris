"""Hi-hat, ride and crash voices (metallic square clusters + noise + modes).

- hat (closed / open): 808-style six detuned square oscillators through a
  band-pass and a high-pass, mixed with high-passed noise; closed hats decay
  in 25-120 ms, open hats in 0.2-0.9 s. Slightly stereo (decorrelated noise).
- ride: metallic cluster + inharmonic bell partials (FM-ish dense spectrum)
  + noise wash, 1-3.5 s decay, with a stick "ping".
- crash: noise + metallic cluster through a closing low-pass, 1.5-4.5 s.
"""

from __future__ import annotations

import numpy as np

from gen.render.engines.drum_common import Hit, sfilt, bandnoise, env_exp, finish, metal, modal, n_for, stereo_pair, tvec

# Roland TR-808 cymbal/hat square oscillator frequencies (Hz).
F808 = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def _metal_band(p: dict, h: Hit, n: int, scale: float) -> np.ndarray:
    """Square cluster (808 ratios times `scale`, jittered) band-passed high."""
    sr = h.sr
    jit = 1.0 + h.rng.normal(0.0, p.get("detune", 0.01), len(F808))
    sq = metal([f * scale * h.pm * j for f, j in zip(F808, jit)], n, sr, h.rng)
    x = sfilt(sq, p["bp_hz"] * h.pm, p.get("bp_q", 1.2), sr, "bp")
    return sfilt(x, p["hp_hz"], 0.7071, sr, "hp", stages=2)


def hat(p: dict, h: Hit) -> np.ndarray:
    """Render one closed or open hi-hat variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm * (0.75 + 0.25 * min(b, 1.2))
    n = n_for(d, sr, extra_s=0.005)
    t = tvec(n, sr)
    env = env_exp(t, d)
    # Closed hats get an extra fast initial drop (stick + tight cymbals).
    env = env * (p.get("snap", 0.3) * env_exp(t, d * 0.25) + (1.0 - p.get("snap", 0.3)))
    mix = p["metal"]
    lp = p["lp_hz"] * (0.55 + 0.45 * min(b, 1.2))
    m = _metal_band(p, h, n, p.get("scale", 1.0)) if mix > 0 else np.zeros(n)

    def side() -> np.ndarray:
        """One channel's worth of noise + metal (stereo = two noise seeds)."""
        nz = bandnoise(h.rng, n, sr, hp=p["hp_hz"], lp=lp)
        return (mix * 2.5 * m + (1.0 - mix) * nz) * env

    a = side()
    x = stereo_pair(a, side(), p.get("width", 0.2))
    return finish(x, sr, hp_hz=300.0, fade_ms=4.0)


def ride(p: dict, h: Hit) -> np.ndarray:
    """Render one ride cymbal variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm * (0.8 + 0.2 * min(b, 1.2))
    n = n_for(d, sr)
    t = tvec(n, sr)
    m = _metal_band(p, h, n, p.get("scale", 1.6)) * env_exp(t, d * 0.7)
    # Inharmonic bell partials: random dense set, higher ones decay faster.
    k = int(p.get("partials", 14))
    fr = np.sort(h.rng.uniform(p["bell_lo"], p["bell_hi"], k)) * h.pm
    amps = h.rng.uniform(0.3, 1.0, k) / np.sqrt(np.arange(1, k + 1))
    decs = d * np.clip(1.4 - fr / p["bell_hi"], 0.25, 1.2)
    bell = modal(t, fr, amps, decs, phases=h.rng.uniform(0, 2 * np.pi, k))
    bell = sfilt(bell, 300.0, 0.7071, sr, "hp")
    lp = p["lp_hz"] * (0.5 + 0.5 * min(b, 1.2))

    def wash() -> np.ndarray:
        """Noise wash of one channel."""
        return bandnoise(h.rng, n, sr, hp=3000.0, lp=lp) * env_exp(t, d * 0.6)

    # Each component normalised to its own peak, then mixed (bell / metal / wash).
    nrm = lambda v: v / max(float(np.max(np.abs(v))), 1e-9)  # noqa: E731
    a = p["bell"] * nrm(bell) + 0.8 * nrm(m) + p["wash"] * nrm(wash())
    # Stick ping: bright, very short.
    ping = bandnoise(h.rng, n, sr, hp=5000.0) * env_exp(t, 0.01)
    a = a + p.get("ping", 0.5) * (0.4 + 0.6 * b) * ping
    x = stereo_pair(a, a - p["wash"] * wash(), p.get("width", 0.3))
    return finish(x, sr, hp_hz=200.0, fade_ms=30.0)


def crash(p: dict, h: Hit) -> np.ndarray:
    """Render one crash cymbal variant (bright attack, darkening tail)."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm * (0.75 + 0.25 * min(b, 1.2))
    n = n_for(d, sr)
    t = tvec(n, sr)
    env = env_exp(t, d) * (0.6 + 0.4 * env_exp(t, 0.15))
    m = _metal_band(p, h, n, p.get("scale", 1.3))
    # Closing low-pass, approximated by a crossfade from a bright to a dark
    # static low-pass (much cheaper than a time-varying filter).
    lp0 = p["lp_hz"] * (0.55 + 0.45 * min(b, 1.2))
    xf = env_exp(t, d * 0.5)

    def side() -> np.ndarray:
        """One channel: noise + metal through the closing low-pass."""
        nz = bandnoise(h.rng, n, sr, hp=p["hp_hz"])
        src = p["metal"] * 2.0 * m + (1.0 - p["metal"]) * nz
        dark = sfilt(src, lp0 * 0.35, 0.7071, sr, "lp")
        return (dark + (sfilt(src, lp0, 0.7071, sr, "lp") - dark) * xf) * env

    x = stereo_pair(side(), side(), p.get("width", 0.5))
    return finish(x, sr, hp_hz=150.0, fade_ms=40.0)
