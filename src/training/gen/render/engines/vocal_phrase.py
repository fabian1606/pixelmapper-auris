"""Vocal phrase building: notes -> phrases -> per-sample control curves.

A phrase is a run of monophonic notes sung in one breath: a note continues
the phrase when it starts within `legato_gap_s` after the previous note's
end and the previous note is at least half over (strongly overlapping notes
are harmonies and become separate phrases / voices). Inside a phrase the
voice never stops: pitch glides (portamento) into each legato note, vowels
coarticulate, and the amplitude follows the note velocities smoothly.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from gen.score import Note


def group_phrases(notes: list[Note], legato_gap_s: float, chop: bool) -> list[list[Note]]:
    """Split notes into phrases (lists of consecutive legato notes)."""
    order = sorted(notes, key=lambda n: (n.t, n.pitch))
    if chop:
        return [[n] for n in order]
    open_ph: list[list[Note]] = []
    done: list[list[Note]] = []
    for nt in order:
        target = None
        for ph in open_ph:
            last = ph[-1]
            end = last.t + last.dur
            if last.t + 0.5 * last.dur <= nt.t <= end + legato_gap_s:
                target = ph
                break
        if target is None:
            # Close phrases that can no longer be continued.
            still = []
            for ph in open_ph:
                (done if ph[-1].t + ph[-1].dur + legato_gap_s < nt.t else still).append(ph)
            open_ph = still
            open_ph.append([nt])
        else:
            target.append(nt)
    done.extend(open_ph)
    return sorted(done, key=lambda ph: ph[0].t)


def _smoothstep(n: int) -> np.ndarray:
    """0 -> 1 raised-cosine ramp of n samples."""
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, max(n, 1)))


def _smooth_noise(rng: np.random.Generator, n: int, step: int) -> np.ndarray:
    """Slow random curve (std ~1) by interpolating noise every `step` samples."""
    k = n // step + 3
    pts = rng.standard_normal(k)
    return np.interp(np.arange(n) / step, np.arange(k), pts)


def phrase_curves(ph: list[Note], s0: int, n: int, sr: int, p: dict, rng: np.random.Generator,
                  legato: list[bool]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample pitch (MIDI, float), amplitude and breathiness of a phrase.

    `s0` is the phrase start sample, `n` its length incl. release;
    `legato[k]` says whether note k glides in from note k-1.
    """
    pitch = np.empty(n)
    level = np.empty(n)
    vib_depth = np.zeros(n)
    vib_rate = np.full(n, p.get("vib_rate", 5.5))
    starts = [int(round(nt.t * sr)) - s0 for nt in ph] + [n]
    end_last = int(round((ph[-1].t + ph[-1].dur) * sr)) - s0
    gamma = p.get("vel_gamma", 1.3)
    for k, nt in enumerate(ph):
        s, e = starts[k], max(starts[k + 1], starts[k] + 1)
        pitch[s:e] = nt.pitch
        level[s:e] = max(nt.vel, 0.0) ** gamma
        if legato[k]:
            g = min(int(p.get("glide_s", 0.07) * sr), e - s)
            pitch[s:s + g] = ph[k - 1].pitch + (nt.pitch - ph[k - 1].pitch) * _smoothstep(g)
        elif p.get("scoop_cents", 0.0) > 0:
            g = min(int(0.07 * sr), e - s)
            pitch[s:s + g] -= p["scoop_cents"] / 100.0 * (1.0 - _smoothstep(g))
        # Delayed vibrato with a ramp-in, rate jittered per note.
        d0 = s + int(p.get("vib_delay_s", 0.3) * sr)
        if p.get("vib_depth_cents", 0.0) > 0 and d0 < e:
            ramp = np.clip(np.arange(e - d0) / (0.25 * sr), 0.0, 1.0)
            vib_depth[d0:e] = p["vib_depth_cents"] / 100.0 * ramp * (0.8 + 0.4 * rng.random())
            vib_rate[s:e] = p.get("vib_rate", 5.5) * (0.92 + 0.16 * rng.random())
    vib = vib_depth * np.sin(2.0 * np.pi * np.cumsum(vib_rate) / sr)
    jit = p.get("jitter_cents", 4.0) / 100.0 * _smooth_noise(rng, n, int(0.05 * sr))
    pitch = pitch + vib + jit
    # Amplitude: smoothed velocity steps, attack, shimmer, release after the end.
    tau = int(0.025 * sr)
    a = np.exp(-1.0 / max(tau, 1))
    level, _ = signal.lfilter([1 - a], [1, -a], level, zi=[a * level[0]])
    att = int(max(p.get("attack_s", 0.03), 0.002) * sr)
    level[:att] *= _smoothstep(att)
    level *= 1.0 + 0.06 * _smooth_noise(rng, n, int(0.12 * sr))
    rel_n = n - end_last
    if rel_n > 0:
        level[end_last:] *= np.exp(-6.9 * np.arange(rel_n) / rel_n)
    fo = min(int(0.005 * sr), n)
    level[n - fo:] *= np.linspace(1.0, 0.0, fo)
    # Breathiness: base + extra at the phrase start and in the release.
    breath = np.full(n, p.get("breath", 0.08))
    bs = min(int(0.08 * sr), n)
    breath[:bs] += 0.15 * (1.0 - _smoothstep(bs))
    if rel_n > 0:
        breath[end_last:] += 0.2 * _smoothstep(rel_n)
    return pitch, np.maximum(level, 0.0), np.clip(breath, 0.0, 0.9)


def formant_frames(ph: list[Note], s0: int, n: int, sr: int, hop: int, vowel_seq: list[list[str]],
                   p: dict, table) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame formant freqs/bandwidths with coarticulation smoothing.

    `vowel_seq[k]` is the vowel list of note k (1 = steady, 2 = diphthong:
    the second vowel takes the last ~35 % of the note). `table(v)` returns
    (freqs, bws) of a vowel.
    """
    nf = n // hop + 2
    fr = np.empty((nf, 5))
    bw = np.empty((nf, 5))
    starts = [(int(round(nt.t * sr)) - s0) // hop for nt in ph] + [nf]
    for k in range(len(ph)):
        s, e = starts[k], max(starts[k + 1], starts[k] + 1)
        vs = vowel_seq[k]
        cut = e if len(vs) == 1 else s + int(0.65 * (e - s))
        fr[s:cut], bw[s:cut] = table(vs[0])
        if cut < e:
            fr[cut:e], bw[cut:e] = table(vs[1])
    # Coarticulation: one-pole smoothing of the frame targets.
    tau = max(p.get("coart_s", 0.07) / 3.0 * sr / hop, 1.0)
    a = np.exp(-1.0 / tau)
    fr, _ = signal.lfilter([1 - a], [1, -a], fr, axis=0, zi=a * fr[:1])
    bw, _ = signal.lfilter([1 - a], [1, -a], bw, axis=0, zi=a * bw[:1])
    return np.ascontiguousarray(fr), np.ascontiguousarray(bw)
