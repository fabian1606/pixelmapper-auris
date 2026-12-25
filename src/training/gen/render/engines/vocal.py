"""Vocal engine ("vocal"): formant-synthesis singer and vocal chops.

Notes are grouped into phrases (`vocal_phrase.group_phrases`); each phrase is
one continuous voice (glottal source + aspiration -> formant cascade, see
`vocal_formants`) with portamento into legato notes, delayed vibrato, pitch
scoops, jitter, vowel coarticulation and optional diphthongs. Optional
consonant-like noise bursts ("s", "t", "k") sit exactly at note onsets so
onsets are sharp. Each phrase starts at sample round(first_note.t * sr).

Level: every phrase is normalised so its loudest note (vel = 1) peaks at 0.5;
quieter notes scale by vel ** vel_gamma.

Preset params (ranges in presets_misc.py): voice (0 tenor .. 1 soprano),
formant_scale, oq, tilt, breath, vowels (list), vowel_mode ("fixed" |
"per_note" | "lyric"), diphthong_prob, vib_rate, vib_depth_cents,
vib_delay_s, glide_s, scoop_cents, jitter_cents, attack_s, release_s,
vel_gamma, consonant_prob, consonant_level, legato_gap_s, coart_s, chop (bool).
"""

from __future__ import annotations

import numpy as np

from gen.render.dsp import biquad, midi_to_hz, onepole_hp, to_stereo
from gen.render.engines.base import RenderContext
from gen.render.engines.vocal_formants import HOP, voice_kernel, vowel_formants
from gen.render.engines.vocal_phrase import formant_frames, group_phrases, phrase_curves
from gen.score import Note

# Consonant burst types: (band-pass centre Hz, Q, length s).
CONSONANTS = {"s": (6500.0, 1.5, 0.06), "t": (4000.0, 1.0, 0.015), "k": (2000.0, 1.2, 0.02)}


def _vowel_seq(ph: list[Note], p: dict, rng: np.random.Generator) -> list[list[str]]:
    """Vowel list per note, by the preset's vowel mode."""
    allowed = list(p.get("vowels", ["a"]))
    mode = p.get("vowel_mode", "fixed")
    if mode == "fixed":
        v = str(rng.choice(allowed))
        return [[v] for _ in ph]
    out = []
    for _ in ph:
        seq = [str(rng.choice(allowed))]
        if mode == "lyric" and rng.random() < p.get("diphthong_prob", 0.25):
            seq.append(str(rng.choice(["i", "u", "@"])))
        out.append(seq)
    return out


def _consonants(ph: list[Note], s0: int, n: int, sr: int, p: dict, rng: np.random.Generator,
                legato: list[bool], level: np.ndarray) -> np.ndarray:
    """Noise bursts at selected note onsets (relative to the voiced level)."""
    out = np.zeros(n)
    prob = p.get("consonant_prob", 0.0)
    for k, nt in enumerate(ph):
        if rng.random() >= (prob if not legato[k] else 0.5 * prob):
            continue
        fc, q, ln = CONSONANTS[str(rng.choice(list(CONSONANTS)))]
        s = int(round(nt.t * sr)) - s0
        m = min(int(ln * sr), n - s)
        if m <= 8:
            continue
        t = np.arange(m) / m
        env = np.minimum(t * m / (0.0005 * sr), 1.0) * np.exp(-4.0 * t)
        burst = biquad(rng.standard_normal(m), "bp", fc, sr, q) * env
        ref = max(nt.vel, 0.0) ** p.get("vel_gamma", 1.3)
        out[s:s + m] += burst / max(np.max(np.abs(burst)), 1e-9) * p.get("consonant_level", 0.25) * ref
    return out


def _render_phrase(ph: list[Note], p: dict, sr: int, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """Render one phrase -> (start sample, mono buffer normalised to the level rule)."""
    s0 = int(round(ph[0].t * sr))
    end = max(int(round((nt.t + nt.dur) * sr)) for nt in ph)
    n = end - s0 + int(max(p.get("release_s", 0.12), 0.01) * sr)
    legato = [False] + [ph[k].t <= ph[k - 1].t + ph[k - 1].dur + 0.02 and not p.get("chop") for k in range(1, len(ph))]
    pitch, level, breath = phrase_curves(ph, s0, n, sr, p, rng, legato)
    voice, scale = p.get("voice", 0.5), p.get("formant_scale", 1.0)
    fr, bw = formant_frames(ph, s0, n, sr, HOP, _vowel_seq(ph, p, rng), p,
                            lambda v: vowel_formants(v, voice, scale))
    noise = rng.standard_normal(n)
    y = voice_kernel(midi_to_hz(pitch), level, breath, noise, fr, bw,
                     p.get("oq", 0.6), p.get("tilt", 0.2), float(sr))
    y = onepole_hp(y, 60.0, sr)
    # Normalise so a phrase whose loudest note has vel v peaks at 0.5 * v**gamma.
    top = max(max(nt.vel, 0.0) for nt in ph) ** p.get("vel_gamma", 1.3)
    pk = float(np.max(np.abs(y)))
    if pk > 0:
        y *= 0.5 * top / pk
    y += _consonants(ph, s0, n, sr, p, rng, legato, level)
    return s0, y


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render a vocal layer (dry, stereo (n,2))."""
    p = preset["params"]
    sr = ctx.sr
    out = np.zeros(ctx.n)
    phrases = group_phrases([nt for nt in notes if nt.dur > 0], p.get("legato_gap_s", 0.08), bool(p.get("chop")))
    for i, ph in enumerate(phrases):
        s0, y = _render_phrase(ph, p, sr, ctx.child_rng("phrase", i))
        if s0 < 0 or s0 >= ctx.n:
            continue
        m = min(y.shape[0], ctx.n - s0)
        out[s0:s0 + m] += y[:m]
    ctx.info["vocal"] = {"phrases": len(phrases), "source": "formant_synth"}
    return to_stereo(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0))
