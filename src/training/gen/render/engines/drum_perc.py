"""Shaker, tambourine and hand/latin percussion voices.

- shaker: band-passed noise driven by a cloud of bead grains (first grain at
  sample 0), 40-150 ms.
- tambourine: inharmonic high jingle partials amplitude-driven by grains,
  plus hand-hit noise; 0.12-0.45 s.
- perc kinds (`p["kind"]`): conga, bongo (membrane modes with small pitch
  drop and slap noise), cowbell (808: two squares through a band-pass, two-
  stage decay), woodblock, clave (stiff wooden modes), agogo (bell modes).
"""

from __future__ import annotations

import numpy as np

from gen.render.engines.drum_common import (
    Hit, bandnoise, sfilt, click, env_exp, finish, grains, metal, modal, n_for, stereo_pair, tvec,
)


def shaker(p: dict, h: Hit) -> np.ndarray:
    """Render one shaker variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm
    n = n_for(d, sr, extra_s=0.01)
    t = tvec(n, sr)
    env = grains(h.rng, t, int(p.get("grains", 12)), d * 0.5, p.get("grain_ms", 6.0) / 1000.0)
    env *= env_exp(t, d)
    bp = p["bp_hz"] * h.pm * (0.8 + 0.2 * min(b, 1.2))

    def side() -> np.ndarray:
        """One channel of band-passed bead noise."""
        return sfilt(bandnoise(h.rng, n, sr), bp, p.get("q", 1.0), sr, "bp") * env

    return finish(stereo_pair(side(), side(), p.get("width", 0.3)), sr, hp_hz=400.0, fade_ms=5.0)


def tambourine(p: dict, h: Hit) -> np.ndarray:
    """Render one tambourine variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm
    n = n_for(d, sr)
    t = tvec(n, sr)
    env = grains(h.rng, t, int(p.get("grains", 8)), d * 0.35, 0.02) * env_exp(t, d)
    k = int(p.get("jingles", 10))
    fr = h.rng.uniform(p["jingle_lo"], p["jingle_hi"], k) * h.pm
    jing = modal(t, fr, h.rng.uniform(0.4, 1.0, k), np.full(k, d * 1.5), phases=h.rng.uniform(0, 6.28, k))
    jing = jing * env / np.sqrt(k)
    nz = bandnoise(h.rng, n, sr, hp=5000.0, lp=9000.0 + 6000.0 * b) * env
    hand = p.get("hand", 0.2) * click(h.rng, t, sr, 0.006, hp=200.0, lp=2500.0)
    a = jing + p.get("noise", 0.5) * nz + hand
    x = stereo_pair(a, jing - p.get("noise", 0.5) * nz + hand, p.get("width", 0.25))
    return finish(x, sr, hp_hz=200.0, fade_ms=10.0)


def _membrane_perc(p: dict, h: Hit, t: np.ndarray, d: float) -> np.ndarray:
    """Conga / bongo: low membrane modes + slap noise."""
    f0 = p["f0"] * h.pm
    x = modal(t, [f0, f0 * 1.47, f0 * 1.98], [1.0, 0.35, 0.2], [d, d * 0.6, d * 0.4],
              phases=[0.5, 0.5, 0.5], sweep=0.06, sweep_tau=0.015)
    slap = p.get("slap", 0.3) * (0.3 + 0.7 * h.b)
    return x + slap * click(h.rng, t, h.sr, 0.006, hp=800.0, lp=6000.0)


def perc(p: dict, h: Hit) -> np.ndarray:
    """Render one hand/latin percussion variant (kind in params)."""
    sr, b = h.sr, h.b
    kind = p["kind"]
    d = p["decay"] * h.dm
    n = n_for(d, sr)
    t = tvec(n, sr)
    if kind in ("conga", "bongo"):
        x = _membrane_perc(p, h, t, d)
    elif kind == "cowbell":
        f = p["f0"] * h.pm
        sq = metal([f, f * 1.48], n, sr, h.rng)
        x = sfilt(sq, f * 1.6, 2.0, sr, "bp") * (0.6 * env_exp(t, d * 0.15) + 0.4 * env_exp(t, d))
    elif kind == "agogo":
        f = p["f0"] * h.pm
        x = modal(t, [f, f * 2.68, f * 4.7], [1.0, 0.5, 0.25], [d, d * 0.6, d * 0.3], phases=[1.5, 1.5, 1.5])
    else:
        # Woodblock / clave: stiff wooden bar modes, very short.
        f = p["f0"] * h.pm
        ratios = (1.0, 2.76) if kind == "woodblock" else (1.0, 3.9)
        x = modal(t, [f * r for r in ratios], [1.0, 0.3], [d, d * 0.5], phases=[1.57, 1.57])
    x += p.get("click", 0.2) * (0.3 + 0.7 * b) * click(h.rng, t, sr, 0.001, hp=2000.0)
    return finish(x, sr, hp_hz=60.0, fade_ms=6.0)
