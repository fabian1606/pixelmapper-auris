"""Snare, clap and rim-shot voices.

- snare: tuned membrane modes (ratios 1, 1.59, 2.14, 2.30, 2.65) with a small
  pitch drop + filtered noise (909: bright short noise; acoustic: longer
  low-passed "wires" noise with a rattle) + a stick click.
- clap: several noise bursts ~6-14 ms apart (the first at sample 0), then a
  longer diffuse tail; band-passed.
- rim: two-mode wooden/metal click (808 rim ~ 500 + 1700 Hz) + a tiny burst.
"""

from __future__ import annotations

import numpy as np

from gen.render.dsp import saturate
from gen.render.engines.drum_common import Hit, sfilt, bandnoise, click, env_exp, finish, modal, n_for, tvec, white

# Circular membrane mode ratios (Bessel zeros) used for snare / tom bodies.
MEMBRANE = (1.0, 1.59, 2.14, 2.30, 2.65)


def snare(p: dict, h: Hit) -> np.ndarray:
    """Render one snare variant."""
    sr, b = h.sr, h.b
    nd = p["noise_decay"] * h.dm * (0.8 + 0.2 * min(b, 1.0))
    bd = p["body_decay"] * h.dm
    n = n_for(max(nd, bd), sr)
    t = tvec(n, sr)
    # ── Body modes ─────────────────────────────────────────────────────────
    f0 = p["f0"] * h.pm
    amps = (1.0, 0.65, 0.45, 0.35, 0.25)[: int(p.get("modes", 3))]
    freqs = [f0 * r for r in MEMBRANE[: len(amps)]]
    decs = [bd * (1.0 - 0.15 * k) for k in range(len(amps))]
    ph = h.rng.uniform(0, 0.3, len(amps)) + np.pi / 2 * p.get("phase_click", 0.5)
    body = modal(t, freqs, amps, decs, phases=ph, sweep=p.get("drop", 0.1), sweep_tau=0.012)
    # ── Noise: high-passed, brightness-dependent low-pass ──────────────────
    lp = p["noise_lp"] * (0.45 + 0.55 * min(b, 1.2))
    nz = bandnoise(h.rng, n, sr, hp=p["noise_hp"], lp=lp)
    noise = nz * env_exp(t, nd)
    wires = p.get("wires", 0.0)
    if wires > 0:
        # Snare wires: slightly slower decaying noise with a rattle modulation.
        rattle = 1.0 + 0.35 * np.sin(2 * np.pi * h.rng.uniform(25, 60) * t + h.rng.random() * 6)
        nz2 = bandnoise(h.rng, n, sr, hp=p["noise_hp"] * 1.5, lp=lp * 0.8)
        noise = noise + wires * nz2 * rattle * env_exp(t, nd * 1.3)
    x = p["tone"] * body + (1.0 - p["tone"]) * 1.2 * noise
    # Stick click on top.
    x += p.get("click", 0.3) * (0.3 + 0.7 * b) * click(h.rng, t, sr, 0.0015, hp=2500.0)
    dr = p.get("drive", 0.0)
    if dr > 0.01:
        x = saturate(x / max(np.max(np.abs(x)), 1e-9), dr * (0.6 + 0.4 * min(b, 1.0)), "tanh")
    return finish(x, sr, hp_hz=40.0)


def clap(p: dict, h: Hit) -> np.ndarray:
    """Render one clap variant (first burst starts at sample 0)."""
    sr, b = h.sr, h.b
    tail = p["tail"] * h.dm
    nb = int(p["bursts"])
    spacing = p["spacing_ms"] / 1000.0
    starts = [0.0]
    for _ in range(nb - 1):
        starts.append(starts[-1] + spacing * h.rng.uniform(0.75, 1.25))
    n = n_for(starts[-1] + tail, sr)
    t = tvec(n, sr)
    env = np.zeros(n)
    bt = p.get("burst_ms", 5.0) / 1000.0
    for j, s0 in enumerate(starts):
        i0 = int(round(s0 * sr))
        a = 1.0 if j < nb - 1 else 0.9
        a *= h.rng.uniform(0.75, 1.0) if j else 1.0
        dec = tail if j == nb - 1 else bt
        env[i0:] += a * env_exp(t[: n - i0], dec)
    nz = white(h.rng, n)
    bp = p["bp_hz"] * h.pm * (0.85 + 0.15 * min(b, 1.2))
    x = sfilt(nz, bp, p.get("q", 1.5), sr, "bp")
    # Extra air: a little high-passed noise on top of the band.
    x = x + p.get("air", 0.3) * (0.4 + 0.6 * b) * sfilt(nz, 4000.0, 0.7071, sr, "hp")
    return finish(x * env, sr, hp_hz=80.0)


def rim(p: dict, h: Hit) -> np.ndarray:
    """Render one rim-shot / side-stick variant."""
    sr, b = h.sr, h.b
    d = p["decay"] * h.dm
    n = n_for(d, sr)
    t = tvec(n, sr)
    f = [p["f1"] * h.pm, p["f2"] * h.pm]
    x = modal(t, f, [1.0, p.get("a2", 1.0)], [d, d * 0.8], phases=[np.pi / 2, np.pi / 2])
    x += p.get("click", 0.5) * (0.3 + 0.7 * b) * click(h.rng, t, sr, 0.001, hp=3000.0)
    return finish(x, sr, hp_hz=100.0, fade_ms=4.0)
