"""Cache loading and batching for the model.

All tracks are loaded into RAM once (float16 mel + compact labels). Training
batches are random chunks (one length per batch, mixed tracks), optionally
oversampling chunks that contain a drop onset; tempo augmentation draws a
source chunk of `round(L * r)` frames that is resampled to `L` on the device.
Validation / test iterate full tracks, padded at the end — the model is
causal, so end padding never changes the outputs of real frames.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from augment import resample_time

# ── Constants ────────────────────────────────────────────────────────────────

LABEL_KEYS = ("beat", "downbeat", "boundary", "state", "tension", "bars_to_drop", "energy")
DEFAULT_FPS = 22050.0 / 1024.0
STATE_DROP = 3


# ── Track container ──────────────────────────────────────────────────────────


@dataclass
class Track:
    """One cached track held in RAM."""

    name: str
    mel: np.ndarray  # (T, 80) float16
    labels: dict[str, np.ndarray]  # each (T,)
    fps: float
    bpm: float
    genre: str
    drop_onsets: np.ndarray  # frame indices where state switches into drop

    @property
    def length(self) -> int:
        """Number of frames."""
        return int(self.mel.shape[0])


def load_track(path: Path) -> Track | None:
    """Loads one cache npz; returns None (with a warning) when unreadable."""
    try:
        with np.load(path, allow_pickle=False) as z:
            mel = np.asarray(z["mel"], dtype=np.float16)
            labels = {k: np.asarray(z[k]) for k in LABEL_KEYS}
            fps = float(z["fps"]) if "fps" in z else DEFAULT_FPS
            bpm = float(z["bpm"]) if "bpm" in z else 120.0
            genre = str(z["genre"]) if "genre" in z else ""
    except Exception as exc:  # corrupt / partially written file
        print(f"[data] skip {path.name}: {exc}")
        return None
    t = mel.shape[0]
    if any(v.shape[0] != t for v in labels.values()):
        print(f"[data] skip {path.name}: label length mismatch")
        return None
    labels["beat"] = labels["beat"].astype(np.uint8)
    labels["downbeat"] = labels["downbeat"].astype(np.uint8)
    labels["boundary"] = labels["boundary"].astype(np.uint8)
    labels["state"] = labels["state"].astype(np.int64)
    for k in ("tension", "bars_to_drop", "energy"):
        labels[k] = labels[k].astype(np.float32)
    st = labels["state"]
    onsets = np.nonzero((st[1:] == STATE_DROP) & (st[:-1] != STATE_DROP))[0] + 1
    if t > 0 and st[0] == STATE_DROP:
        onsets = np.concatenate([[0], onsets])
    return Track(path.stem, mel, labels, fps, bpm, genre, onsets.astype(np.int64))


# ── Splits ───────────────────────────────────────────────────────────────────


def _hash_split(name: str) -> str:
    """Deterministic 80/10/10 fallback split by track-name hash."""
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 10
    return "val" if h == 0 else "test" if h == 1 else "train"


def load_splits(cache_dir: Path, available: list[str]) -> dict[str, list[str]]:
    """Reads splits.json (or falls back to a hash split) restricted to the
    tracks that actually exist in the cache. Tracks present in the cache but
    missing from splits.json are assigned by hash."""
    avail = set(available)
    path = cache_dir / "splits.json"
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    listed: set[str] = set()
    if path.exists():
        try:
            raw = json.loads(path.read_text())
            for key in splits:
                names = [n for n in raw.get(key, []) if n in avail]
                splits[key] = names
                listed.update(raw.get(key, []))
        except Exception as exc:
            print(f"[data] splits.json unreadable ({exc}); using hash split")
    for name in sorted(avail - listed):
        splits[_hash_split(name)].append(name)
    return splits


def load_cache(cache_dir: str | Path, max_tracks: int | None = None) -> tuple[dict[str, Track], dict[str, list[str]]]:
    """Loads every `<track>.npz` of the cache into RAM. Returns the tracks by
    name and the splits restricted to loaded tracks."""
    cache_dir = Path(cache_dir)
    files = sorted(p for p in cache_dir.glob("*.npz"))
    if max_tracks:
        files = files[:max_tracks]
    tracks: dict[str, Track] = {}
    for p in files:
        tr = load_track(p)
        if tr is not None and tr.length > 0:
            tracks[tr.name] = tr
    splits = load_splits(cache_dir, list(tracks))
    return tracks, splits


def state_class_weights(tracks: list[Track], cache_dir: Path | None = None, n_classes: int = 5,
                        power: float = 0.5, max_weight: float = 10.0) -> np.ndarray:
    """Class weights for the state CE: from `<cache>/stats.json` (key
    `state_weights` / `state_loss_weights_inv_sqrt`, or `state_counts` /
    `state_frames` / `state_share`) when present, else
    from the training labels; weight ~ (1 / freq) ** power, normalised so the
    frame-weighted mean is 1, clipped to `max_weight`."""
    counts = None
    if cache_dir is not None and (cache_dir / "stats.json").exists():
        try:
            stats = json.loads((cache_dir / "stats.json").read_text())
            for key in ("state_weights", "state_loss_weights_inv_sqrt"):
                if key in stats:
                    val = stats[key]
                    # Dict keyed by state name (build_dataset.py) or a plain list.
                    if isinstance(val, dict):
                        from model import STATE_NAMES

                        val = [val.get(n, 1.0) for n in STATE_NAMES]
                    return np.asarray(val, dtype=np.float32)[:n_classes]
            for key in ("state_counts", "state_frames", "state_share"):
                if key in stats:
                    val = stats[key]
                    counts = np.asarray(list(val.values()) if isinstance(val, dict) else val, dtype=np.float64)
                    break
        except Exception as exc:
            print(f"[data] stats.json unreadable ({exc}); counting labels")
    if counts is None or counts.shape[0] < n_classes:
        counts = np.zeros(n_classes, dtype=np.float64)
        for tr in tracks:
            counts += np.bincount(tr.labels["state"], minlength=n_classes)[:n_classes]
    freq = counts / max(counts.sum(), 1.0)
    w = np.where(freq > 0, (1.0 / np.maximum(freq, 1e-9)) ** power, 0.0)
    w = w / max((w * freq).sum(), 1e-9)
    return np.minimum(w, max_weight).astype(np.float32)


# ── Training batches ─────────────────────────────────────────────────────────


class ChunkSampler:
    """Draws random training batches of chunks from RAM tracks."""

    def __init__(self, tracks: list[Track], batch_size: int = 16, min_len: int = 1024, max_len: int = 2048,
                 tempo_range: float = 0.08, drop_oversample: float = 0.25, seed: int = 0) -> None:
        self.tracks = [t for t in tracks if t.length >= 64]
        if not self.tracks:
            raise ValueError("no usable training tracks")
        self.batch_size = batch_size
        self.min_len = min_len
        self.max_len = max_len
        self.tempo_range = tempo_range
        self.drop_oversample = drop_oversample
        self.rng = random.Random(seed)
        self.drop_tracks = [t for t in self.tracks if t.drop_onsets.size > 0]
        # Track sampling proportional to length => uniform over frames.
        lengths = np.array([t.length for t in self.tracks], dtype=np.float64)
        self.cum = np.cumsum(lengths / lengths.sum())
        self.total_frames = int(lengths.sum())

    def steps_per_epoch(self) -> int:
        """Batches so that one epoch covers ~every training frame once."""
        mean_len = 0.5 * (self.min_len + self.max_len)
        return max(1, int(self.total_frames / (mean_len * self.batch_size)))

    def _pick_track(self) -> Track:
        """Length-weighted random track."""
        u = self.rng.random()
        return self.tracks[min(int(np.searchsorted(self.cum, u)), len(self.tracks) - 1)]

    def _chunk(self, src_len: int) -> tuple[Track, int]:
        """Chooses a track and start frame; with prob `drop_oversample` the
        chunk is placed so that it contains a drop onset (in its later half
        so the model sees the build-up before it)."""
        if self.drop_tracks and self.rng.random() < self.drop_oversample:
            tr = self.rng.choice(self.drop_tracks)
            onset = int(self.rng.choice(list(tr.drop_onsets)))
            pos = int(src_len * self.rng.uniform(0.5, 0.95))
            start = onset - pos
        else:
            tr = self._pick_track()
            start = self.rng.randint(-src_len // 8, max(tr.length - src_len + src_len // 8, 0))
        start = max(0, min(start, max(tr.length - src_len, 0)))
        return tr, start

    def sample(self, device: torch.device) -> dict[str, torch.Tensor]:
        """One batch on `device`: mel (B, L, 80) float32 + labels (B, L)."""
        # Few distinct shapes: MPS compiles kernels per input shape, so chunk
        # lengths come in steps of 256 frames and tempo source lengths in
        # steps of 32 frames (tempo resolution ~1.5-3 %).
        lengths = list(range(self.min_len, self.max_len + 1, 256)) or [self.min_len]
        length = max(8, (self.rng.choice(lengths) // 8) * 8)
        rate = 1.0 + self.rng.uniform(-self.tempo_range, self.tempo_range) if self.tempo_range > 0 else 1.0
        src_len = max(16, int(round(length * rate / 32.0)) * 32)
        mel = np.zeros((self.batch_size, src_len, 80), dtype=np.float16)
        labels = {k: np.zeros((self.batch_size, src_len), dtype=np.float32 if k in ("tension", "energy") else
                              np.int64 if k == "state" else np.float32 if k == "bars_to_drop" else np.uint8)
                  for k in LABEL_KEYS}
        labels["bars_to_drop"][:] = -1.0
        labels["state"][:] = 4  # padding of short tracks = silence
        for b in range(self.batch_size):
            tr, start = self._chunk(src_len)
            n = min(src_len, tr.length - start)
            mel[b, :n] = tr.mel[start : start + n]
            for k in LABEL_KEYS:
                labels[k][b, :n] = tr.labels[k][start : start + n]
        batch = {"mel": torch.from_numpy(mel).to(device).float()}
        for k, v in labels.items():
            batch[k] = torch.from_numpy(v).to(device)
        return resample_time(batch, length)


# ── Full-track evaluation batches ────────────────────────────────────────────


def iter_full_tracks(tracks: list[Track], device: torch.device, batch_size: int = 8):
    """Yields (track_list, batch) with full tracks padded at the end to a
    multiple of 8 frames. Tracks are grouped by similar length."""
    order = sorted(tracks, key=lambda t: t.length)
    for i in range(0, len(order), batch_size):
        group = order[i : i + batch_size]
        tmax = max(t.length for t in group)
        tmax = ((tmax + 7) // 8) * 8
        mel = np.zeros((len(group), tmax, 80), dtype=np.float32)
        for b, tr in enumerate(group):
            mel[b, : tr.length] = tr.mel
        yield group, torch.from_numpy(mel).to(device)
