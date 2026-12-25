"""Tom voice: membrane modes with a downward pitch sweep plus stick attack.

Electronic toms (808/909-ish) use a pure sine body with a bigger sweep;
acoustic-ish toms add higher membrane modes and some head/shell noise.
Params: f0, sweep, sweep_tau, decay, modes (1-4), noise, click.
"""

from __future__ import annotations

import numpy as np

from gen.render.engines.drum_common import Hit, bandnoise, click, env_exp, finish, modal, n_for, tvec
from gen.render.engines.drum_snare import MEMBRANE


def tom(p: dict, h: Hit) -> np.ndarray:
    """Render one tom variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm * (0.8 + 0.2 * min(b, 1.0))
    n = n_for(d, sr)
    t = tvec(n, sr)
    k = int(p.get("modes", 3))
    f0 = p["f0"] * h.pm
    amps = (1.0, 0.45, 0.3, 0.2)[:k]
    freqs = [f0 * r for r in MEMBRANE[:k]]
    decs = [d * (1.0 - 0.2 * j) for j in range(k)]
    sweep = p["sweep"] * (0.6 + 0.4 * min(b, 1.2))
    x = modal(t, freqs, amps, decs, phases=[0.4] * k, sweep=sweep, sweep_tau=p.get("sweep_tau", 0.05))
    nz = p.get("noise", 0.0)
    if nz > 0:
        x += nz * bandnoise(h.rng, n, sr, hp=150.0, lp=1500.0 + 3000.0 * b) * env_exp(t, d * 0.3)
    x += p.get("click", 0.3) * (0.3 + 0.7 * b) * click(h.rng, t, sr, 0.002, hp=2000.0)
    return finish(x, sr, hp_hz=25.0, fade_ms=12.0)
