"""Engine interface shared by all instrument engines.

An engine is a module in `gen.render.engines` exposing

    def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray

returning the DRY layer signal, float64 `(ctx.n, 2)` (no layer fx, no mix
level, no pan: the mixer adds those). Rules every engine follows:

- Timing: the sound of a note starts at sample `round(note.t * ctx.sr)` with
  energy right at that sample (no pre-delay, no random start offsets). Use
  `place_voices` which does exactly that.
- Level: a single note at vel = 1 peaks around 0.5 (-6 dBFS). Velocity
  changes level (and ideally timbre) with the preset's response curve.
- No clicks: pitched voices get >= 1-3 ms attack and a release fade; drums
  may start with a deliberate transient at sample 0 but must end smoothly.
- No DC (high-pass/DC-block asymmetric material), no NaN/inf, no denormals.
- Determinism: randomness only from `ctx.rng` (layer-seeded) or rngs derived
  via `ctx.child_rng(...)`; never the global numpy RNG.
- Engine-specific findings worth reporting (e.g. which samples were used)
  go into `ctx.info` (JSON-serialisable).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from gen.score import Note


@dataclass
class RenderContext:
    """Everything an engine may know about the track it renders into."""

    sr: int  # sample rate
    n: int  # stem length in samples
    tempo_bpm: float  # nominal tempo (for tempo-synced engine features)
    style: str  # genre key of the score
    layer_id: str  # id of the layer being rendered
    score_seed: int  # score seed (e.g. to pick one drum kit per track)
    rng: np.random.Generator  # layer-specific deterministic RNG
    library: Any = None  # gen.sounds.library.SampleLibrary or None
    info: dict = field(default_factory=dict)  # engine report -> RenderResult.layer_info

    def child_rng(self, *keys) -> np.random.Generator:
        """Deterministic RNG derived from (score seed, layer id, keys)."""
        h = [self.score_seed & 0xFFFFFFFF, zlib.crc32(self.layer_id.encode())]
        for k in keys:
            h.append(zlib.crc32(str(k).encode()))
        return np.random.default_rng(h)


VoiceFn = Callable[[Note, int], np.ndarray]


def place_voices(notes: list[Note], ctx: RenderContext, voice_fn: VoiceFn, out: np.ndarray | None = None) -> np.ndarray:
    """Render every note with `voice_fn(note, index)` and add it at its onset.

    `voice_fn` returns a mono `(m,)` or stereo `(m,2)` buffer whose sample 0 is
    the note onset. Buffers are truncated at the stem end. Returns `(n,2)`.
    """
    if out is None:
        out = np.zeros((ctx.n, 2), dtype=np.float64)
    for i, note in enumerate(notes):
        s = int(round(note.t * ctx.sr))
        if s >= ctx.n or s < 0:
            continue
        buf = voice_fn(note, i)
        if buf is None or buf.shape[0] == 0:
            continue
        m = min(buf.shape[0], ctx.n - s)
        if buf.ndim == 1:
            out[s:s + m] += buf[:m, None]
        else:
            out[s:s + m] += buf[:m]
    return out


class VoiceCache:
    """Tiny dict cache for rendered one-shots keyed by e.g.
    (velocity bucket, round-robin index, pitch). Values are returned as-is,
    so callers must not modify them in place."""

    def __init__(self, max_items: int = 512):
        self.max_items = max_items
        self._d: dict = {}

    def get(self, key, make: Callable[[], np.ndarray]) -> np.ndarray:
        """Cached value for `key`, created with `make()` when missing."""
        v = self._d.get(key)
        if v is None:
            v = make()
            if len(self._d) < self.max_items:
                self._d[key] = v
        return v


def vel_bucket(vel: float, n_buckets: int = 12) -> int:
    """Quantise a 0..1 velocity into one of `n_buckets` cache buckets."""
    return int(min(max(vel, 0.0), 1.0) * (n_buckets - 1) + 0.5)


def bucket_vel(b: int, n_buckets: int = 12) -> float:
    """Centre velocity of a cache bucket (inverse of `vel_bucket`)."""
    return b / (n_buckets - 1)


def note_release_end(notes: list[Note], i: int) -> float | None:
    """Onset time of the next note after `notes[i]` (monophonic engines)."""
    return notes[i + 1].t if i + 1 < len(notes) else None
