"""Helpers shared by the pitched synth engines (subtractive, fm, organ, piano).

- velocity response (`vel_gain`), cache-key buckets (`dur_bucket`)
- monophonic voice allocation: `legato_chains` groups overlapping notes into
  chains (one continuous voice with glide), `place_mono` adds chain buffers at
  their onsets and cuts each one with a short fade when the next chain starts
- `normalise_gain`: preset-level gain so that one vel=1 note peaks ~0.5
- `finish`: DC block + NaN/denormal guard for the finished dry stem
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from gen.render import dsp
from gen.render.engines.base import RenderContext
from gen.score import Note

# Target peak of a single vel=1 note (engine interface, base.py).
TARGET_PEAK = 0.5
# Fade (s) applied to a mono voice when the next voice cuts it.
CUT_FADE_S = 0.004
# A note counts as legato when it starts before (or within this many seconds
# after) the end of the previous note.
LEGATO_EPS_S = 0.004


# ── Velocity / buckets ──────────────────────────────────────────────────────


def vel_gain(vel: float, sens: float = 0.8, curve: float = 1.6) -> float:
    """Amplitude factor of a 0..1 velocity.

    `sens` 0..1 is the velocity sensitivity (0 = organ-like, constant level),
    `curve` > 1 makes soft notes softer (dB range grows with sens * curve).
    """
    v = min(max(vel, 0.0), 1.0)
    return (1.0 - sens) + sens * v ** curve


def dur_bucket(dur: float) -> int:
    """Quantise a note duration for voice caching (10 ms steps up to 1 s,
    coarser above so long pad notes still hit the cache)."""
    d = max(dur, 0.0)
    if d < 1.0:
        return int(round(d * 100))
    return 100 + int(round((d - 1.0) * 20))  # 50 ms steps


def bucket_dur(b: int) -> float:
    """Centre duration (s) of `dur_bucket` bucket `b`."""
    return b / 100.0 if b <= 100 else 1.0 + (b - 100) / 20.0


# ── Monophonic allocation ───────────────────────────────────────────────────


def legato_chains(notes: list[Note]) -> list[list[int]]:
    """Group time-sorted note indices into legato chains.

    A note joins the current chain when it starts before the previous note
    has ended (overlap / legato) or carries the tag "slide"; otherwise it
    starts a new chain. Notes are expected sorted by `t` (the caller sorts).
    """
    chains: list[list[int]] = []
    prev_end = -1e9
    prev_t = -1e9
    for i, nt in enumerate(notes):
        legato = nt.t > prev_t and (nt.t <= prev_end + LEGATO_EPS_S or "slide" in nt.tags)
        if chains and legato:
            chains[-1].append(i)
        else:
            chains.append([i])
        prev_end = nt.t + nt.dur
        prev_t = nt.t
    return chains


def place_mono(starts: list[int], bufs: list[np.ndarray], n: int, out: np.ndarray, sr: int) -> np.ndarray:
    """Add voice buffers at sample `starts[k]`; each voice is cut with a
    CUT_FADE_S linear fade beginning where the next voice starts (mono synth
    voice stealing). `out` is (n, 2); buffers are mono or stereo."""
    fade = max(int(CUT_FADE_S * sr), 1)
    for k, (s, buf) in enumerate(zip(starts, bufs)):
        if buf is None or s >= n or s < 0:
            continue
        m = min(buf.shape[0], n - s)
        if k + 1 < len(starts):
            cut = starts[k + 1] - s
            if cut < m:
                m2 = min(cut + fade, m)
                buf = buf[:m2].copy()
                w = np.linspace(1.0, 0.0, m2 - cut)
                buf[cut:m2] *= w if buf.ndim == 1 else w[:, None]
                m = m2
        if buf.ndim == 1:
            out[s:s + m] += buf[:m, None]
        else:
            out[s:s + m] += buf[:m]
    return out


# ── Level / cleanup ─────────────────────────────────────────────────────────


def normalise_gain(render_ref: Callable[[], np.ndarray]) -> float:
    """Gain that makes the reference voice (one vel=1 note) peak at TARGET_PEAK."""
    ref = render_ref()
    pk = float(np.max(np.abs(ref))) if ref.size else 0.0
    if not math.isfinite(pk) or pk < 1e-9:
        return 1.0
    return TARGET_PEAK / pk


def median_pitch(notes: list[Note], default: int = 60) -> int:
    """Median MIDI pitch of the notes (reference pitch for normalisation)."""
    if not notes:
        return default
    return int(np.median([n.pitch for n in notes]))


def finish(out: np.ndarray, sr: int, dc_hz: float = 7.0) -> np.ndarray:
    """DC-block the stem, replace NaN/inf and flush denormal-size values."""
    out = dsp.onepole_hp(out, dc_hz, sr)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out[np.abs(out) < 1e-30] = 0.0
    return out


class HeldCache:
    """Duration-independent voice cache.

    Stores the *held* sound of a key (e.g. pitch, velocity bucket) and
    derives each note from it: the first `gate_s` seconds are copied, after
    the gate a release envelope exp(-6.9 t / release_s) (-60 dB after
    release_s) is applied and the last 3 ms are faded. The held buffer is
    re-rendered longer on demand; `render_held(key, length_s)` may return a
    shorter buffer when the sound has died away naturally. LRU-bounded by
    bytes (float32 storage).
    """

    def __init__(self, render_held: Callable[[tuple, float], np.ndarray], sr: int, max_mb: float = 300.0,
                 min_len_s: float = 1.0):
        self.render_held = render_held
        self.sr = sr
        self.min_len_s = min_len_s
        self.max_bytes = int(max_mb * 1e6)
        self._d: dict = {}  # key -> (buffer float32, requested length in samples); insertion = LRU order
        self._bytes = 0
        self.renders = 0

    def _held(self, key: tuple, need: int) -> np.ndarray:
        """Held buffer for `key` with at least `need` samples (or naturally ended)."""
        hit = self._d.pop(key, None)
        if hit is not None and (hit[1] >= need or hit[0].shape[0] < hit[1]):
            self._d[key] = hit  # move to the end (most recently used)
            return hit[0]
        if hit is not None:
            self._bytes -= hit[0].nbytes
        req = int(max(need * 1.5, self.sr * self.min_len_s))
        buf = np.asarray(self.render_held(key, req / self.sr), dtype=np.float32)
        self.renders += 1
        self._d[key] = (buf, req)
        self._bytes += buf.nbytes
        while self._bytes > self.max_bytes and len(self._d) > 1:
            old = next(iter(self._d))
            self._bytes -= self._d.pop(old)[0].nbytes
        return buf

    def note(self, key: tuple, gate_s: float, release_s: float, scale: float = 1.0) -> np.ndarray:
        """Buffer of one note: held sound for gate_s, then the release tail.
        `scale` is an extra gain (exact velocity level on top of a bucketed timbre)."""
        sr = self.sr
        g = max(int(gate_s * sr), 1)
        m = g + int(release_s * sr) + 1
        held = self._held(key, m)
        m = min(m, held.shape[0])
        buf = held[:m].astype(np.float64)
        if scale != 1.0:
            buf *= scale
        if g < m:
            rel = np.exp(-6.9 * np.arange(m - g) / (max(release_s, 1e-3) * sr))
            buf[g:] *= rel if buf.ndim == 1 else rel[:, None]
        return dsp.fade_edges(buf, sr, 0.0, 3.0)


def voice_seed(ctx: RenderContext, *keys) -> int:
    """Deterministic integer seed for one voice (phases / noise)."""
    return int(ctx.child_rng(*keys).integers(0, 2**31 - 1))


def sorted_notes(notes: list[Note]) -> list[Note]:
    """Notes sorted by onset (stable), the order mono allocation needs."""
    return sorted(notes, key=lambda nt: nt.t)
