"""Kick drum voice: pitched sine/triangle body with a pitch envelope, a
beater/click transient and optional saturation.

Covers 808 (long boomy tail, slow sweep, little click), 909 (fast sweep,
noisy click, mid decay), techno rumble kicks (drive), and acoustic-ish
kicks (short low body, felt beater thump, a little shell noise).

Params (see presets_drums.py for ranges): f_end, sweep, sweep_tau, decay,
hold, tri, phase0, click, click_decay, click_hp, beater_hz, beater, drive,
drive_kind, shell (acoustic shell noise level), sub (2nd low-sine layer).
"""

from __future__ import annotations

import numpy as np

from gen.render.dsp import saturate
from gen.render.engines.drum_common import Hit, sfilt, bandnoise, click, env_exp, finish, n_for, tvec


def kick(p: dict, h: Hit) -> np.ndarray:
    """Render one kick variant."""
    sr, b = h.sr, h.b
    decay = p["decay"] * h.dm * (0.8 + 0.2 * min(b, 1.0))
    hold = p.get("hold", 0.0)
    n = n_for(decay + hold, sr)
    t = tvec(n, sr)
    # ── Body: pitch envelope from f_end * sweep down to f_end ──────────────
    f1 = p["f_end"] * h.pm
    sweep = 1.0 + (p["sweep"] - 1.0) * (0.7 + 0.3 * min(b, 1.2))
    f = f1 + f1 * (sweep - 1.0) * np.exp(-t / p["sweep_tau"])
    ph = 2 * np.pi * (np.cumsum(f) / sr + p.get("phase0", 0.0))
    body = np.sin(ph)
    tri = p.get("tri", 0.0)
    if tri > 0:
        body = (1.0 - tri) * body + tri * (2.0 / np.pi) * np.arcsin(np.clip(np.sin(ph), -1, 1))
    # Amplitude: optional hold, then exponential decay (808 tails are long).
    th = np.maximum(t - hold, 0.0)
    amp = env_exp(th, decay)
    x = body * amp
    # Optional sub layer an octave-ish below the body's end pitch (fat 808s).
    sub = p.get("sub", 0.0)
    if sub > 0:
        x += sub * np.sin(2 * np.pi * np.cumsum(f * 0.5) / sr) * env_exp(th, decay * 1.1)
    # ── Transient: noise click + short beater sine ─────────────────────────
    cl = p.get("click", 0.0) * (0.35 + 0.65 * b)
    if cl > 0:
        x += cl * click(h.rng, t, sr, p.get("click_decay", 0.003), hp=p.get("click_hp", 1500.0))
    bt = p.get("beater", 0.0) * (0.3 + 0.7 * b)
    if bt > 0:
        bf = p.get("beater_hz", 1800.0) * h.pm
        x += bt * np.sin(2 * np.pi * bf * t) * env_exp(t, 0.012)
    # Acoustic shell / head noise: low-passed noise with a short decay.
    sh = p.get("shell", 0.0)
    if sh > 0:
        x += sh * bandnoise(h.rng, n, sr, hp=60.0, lp=900.0 + 1500.0 * b) * env_exp(t, 0.08 * h.dm)
    # ── Drive: more at high velocity ───────────────────────────────────────
    dr = p.get("drive", 0.0) * (0.6 + 0.4 * min(b, 1.0))
    if dr > 0.01:
        x = saturate(x / max(np.max(np.abs(x)), 1e-9), dr, p.get("drive_kind", "tanh"))
        # Tame the fizz saturation adds above the click band.
        x = sfilt(x, 9000.0, 0.7071, sr, "lp")
    return finish(x, sr, hp_hz=12.0, fade_ms=15.0)
