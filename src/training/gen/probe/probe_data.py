"""Data for the probe: loading Harmonix / generated caches (same npz format,
read with train/data.py), real-fraction subsets, and a multi-pool chunk
sampler that mixes sources per chunk with fixed weights.

Batches follow train/data.py `ChunkSampler`: 16 chunks, one length per batch
from {1024, 1280, ..., 2048} frames, optional tempo augmentation (+-8 %,
`resample_time` from train/augment.py). No drop oversampling (no state head)
and no mic augmentation (clean domain on both sides).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from gen.probe.common import HEADS  # also puts train/ on sys.path

from augment import resample_time  # noqa: E402  (train/augment.py)
from data import Track, load_cache  # noqa: E402  (train/data.py)

# ── Loading ──────────────────────────────────────────────────────────────────


def load_set(cache_dir: str | Path) -> tuple[dict[str, Track], dict[str, list[str]]]:
    """Loads a cache folder (Harmonix or a converted generated set) and its
    splits (splits.json, else a name-hash 80/10/10 split)."""
    tracks, splits = load_cache(cache_dir)
    for tr in tracks.values():
        # Only the event labels are needed; free the rest (RAM).
        tr.labels = {k: tr.labels[k] for k in HEADS}
    return tracks, splits


def real_subset(names: list[str], fraction: float, seed: int) -> list[str]:
    """Deterministic random subset of `fraction` of the tracks (>= 1 track).
    Nested across fractions for a fixed seed (10 % is inside 25 %)."""
    if fraction >= 1.0:
        return list(names)
    order = sorted(names)
    random.Random(seed).shuffle(order)
    return sorted(order[: max(1, int(round(len(order) * fraction)))])


# ── Sampler ──────────────────────────────────────────────────────────────────


class MixSampler:
    """Random training chunks from one or more pools of tracks. Each chunk
    picks a pool with probability `weights[i]`, then a track proportional to
    its length (uniform over frames inside the pool)."""

    def __init__(self, pools: list[list[Track]], weights: list[float], batch_size: int = 16,
                 min_len: int = 1024, max_len: int = 2048, tempo_range: float = 0.08, seed: int = 0) -> None:
        self.pools = [[t for t in p if t.length >= 64] for p in pools]
        if not all(self.pools):
            raise ValueError("empty training pool")
        w = np.asarray(weights, dtype=np.float64)
        self.pool_cum = np.cumsum(w / w.sum())
        self.track_cum = []
        for p in self.pools:
            lengths = np.array([t.length for t in p], dtype=np.float64)
            self.track_cum.append(np.cumsum(lengths / lengths.sum()))
        self.batch_size = batch_size
        self.lengths = list(range(min_len, max_len + 1, 256)) or [min_len]
        self.tempo_range = tempo_range
        self.rng = random.Random(seed)

    def _pick(self) -> Track:
        """Pool by weight, then a length-weighted track of that pool."""
        pi = min(int(np.searchsorted(self.pool_cum, self.rng.random())), len(self.pools) - 1)
        cum = self.track_cum[pi]
        ti = min(int(np.searchsorted(cum, self.rng.random())), len(cum) - 1)
        return self.pools[pi][ti]

    def sample(self, device: torch.device) -> dict[str, torch.Tensor]:
        """One batch on `device`: mel (B, L, 80) float32 + event labels (B, L)."""
        length = max(8, (self.rng.choice(self.lengths) // 8) * 8)
        rate = 1.0 + self.rng.uniform(-self.tempo_range, self.tempo_range) if self.tempo_range > 0 else 1.0
        # Source lengths in steps of 32 frames: few shapes for MPS kernels.
        src_len = max(16, int(round(length * rate / 32.0)) * 32)
        mel = np.zeros((self.batch_size, src_len, 80), dtype=np.float16)
        labels = {k: np.zeros((self.batch_size, src_len), dtype=np.uint8) for k in HEADS}
        for b in range(self.batch_size):
            tr = self._pick()
            # Same start placement as train/data.py (chunks may overhang the ends a bit).
            start = self.rng.randint(-src_len // 8, max(tr.length - src_len + src_len // 8, 0))
            start = max(0, min(start, max(tr.length - src_len, 0)))
            n = min(src_len, tr.length - start)
            mel[b, :n] = tr.mel[start : start + n]
            for k in HEADS:
                labels[k][b, :n] = tr.labels[k][start : start + n]
        batch = {"mel": torch.from_numpy(mel).to(device).float()}
        batch.update({k: torch.from_numpy(v).to(device) for k, v in labels.items()})
        return resample_time(batch, length)


def iter_full_tracks(tracks: list[Track], device: torch.device, batch_size: int = 8):
    """Yields (tracks, mel batch) of full tracks, end-padded to a multiple of
    8 frames, grouped by length (causal model: padding never changes outputs)."""
    order = sorted(tracks, key=lambda t: t.length)
    for i in range(0, len(order), batch_size):
        group = order[i : i + batch_size]
        tmax = ((max(t.length for t in group) + 7) // 8) * 8
        mel = np.zeros((len(group), tmax, 80), dtype=np.float32)
        for b, tr in enumerate(group):
            mel[b, : tr.length] = tr.mel
        yield group, torch.from_numpy(mel).to(device)
