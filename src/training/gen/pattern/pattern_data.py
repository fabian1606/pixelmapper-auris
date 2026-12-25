"""Data of the pattern model: generated tracks (mel from the probe cache +
targets of this package) and real Harmonix tracks (mel + beat / downbeat /
boundary only), held in RAM, and a chunk sampler with a fixed number of real
and generated chunks per batch.

Every track carries one uint8 label matrix (T, K) with the columns of `COL`:
    grid 3 (beat, downbeat, boundary impulses) | soft 5 (soft event targets) |
    salw 5 (salience windows) | act 1 (fade) | state 1 | reg 5 (energy, tension, same1, same4, age)
Real tracks have zeros outside `grid`; the loss masks them with `is_gen`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gen.pattern.common import EVENTS, FRAMES, GEN_MEL_CACHE, GRID, HARMONIX_CACHE, REGS, TARGETS
from gen.pattern.targets import salience_window, soft_events

from data import load_cache  # noqa: E402  (train/data.py)

# ── Label matrix layout ──────────────────────────────────────────────────────


def _layout() -> dict[str, slice]:
    """Column slices of the label matrix."""
    out, i = {}, 0
    for name, n in (("grid", len(GRID)), ("soft", len(EVENTS)), ("salw", len(EVENTS)), ("act", len(FRAMES)),
                    ("state", 1), ("reg", len(REGS))):
        out[name] = slice(i, i + n)
        i += n
    return out


COL = _layout()
N_COLS = COL["reg"].stop
# Optional columns after N_COLS, only on annotated real songs (listener_data.py): trust per event type, suspense, suspense known.
COL["trust"], COL["suspense"], COL["suspense_known"] = slice(N_COLS, N_COLS + len(EVENTS)), N_COLS + len(EVENTS), N_COLS + len(EVENTS) + 1
N_ALL = N_COLS + len(EVENTS) + 2


@dataclass
class PTrack:
    """One track in RAM."""

    name: str
    mel: np.ndarray  # (T, 80) float16
    lab: np.ndarray  # (T, N_COLS) uint8
    is_gen: bool
    imp: np.ndarray | None = None  # (len(EVENTS), T) salience impulses (generated tracks; evaluation)
    genre: str = ""

    @property
    def length(self) -> int:
        """Number of frames."""
        return int(self.mel.shape[0])


# ── Loading ──────────────────────────────────────────────────────────────────


def load_gen_track(name: str, mel_dir: Path = GEN_MEL_CACHE, tgt_dir: Path = TARGETS, lookahead: int = 0) -> PTrack:
    """Generated track -> PTrack. `lookahead` > 0 delays every label by that
    many frames (the model then sees `lookahead` frames of future; diagnostic only)."""
    with np.load(mel_dir / f"{name}.npz") as z:
        mel = np.asarray(z["mel"], np.float16)
        grid = np.stack([np.asarray(z[k], np.uint8) for k in GRID], axis=1)
    with np.load(tgt_dir / f"{name}.npz") as z:
        imp, act, state, reg = (np.asarray(z[k]) for k in ("imp", "act", "state", "reg"))
    lab = np.concatenate([grid, soft_events(imp).T, salience_window(imp).T, act.T, state[:, None], reg.T], axis=1)
    if lookahead > 0:
        pad = np.zeros((lookahead, lab.shape[1]), np.uint8)
        pad[:, COL["state"]] = 4  # silence before the track
        lab = np.concatenate([pad, lab[:-lookahead]], axis=0)
        imp = np.concatenate([np.zeros((imp.shape[0], lookahead), np.uint8), imp[:, :-lookahead]], axis=1)
    return PTrack(name, mel, np.ascontiguousarray(lab), True, imp, name.split("_")[0])


def load_gen(split: str | None = None, mel_dir: Path = GEN_MEL_CACHE, lookahead: int = 0) -> tuple[dict[str, PTrack], dict]:
    """All generated tracks of one split (None = all) + the splits dict."""
    splits = json.loads((mel_dir / "splits.json").read_text())
    names = splits[split] if split else sum(splits.values(), [])
    return {n: load_gen_track(n, mel_dir, lookahead=lookahead) for n in names}, splits


def load_real(cache_dir: Path = HARMONIX_CACHE, keep: tuple[str, ...] = ("train", "val")) -> tuple[dict[str, PTrack], dict]:
    """Harmonix tracks of the given splits as PTracks (labels: grid columns only)."""
    tracks, splits = load_cache(cache_dir)
    out = {}
    for split in keep:
        for n in splits[split]:
            tr = tracks[n]
            lab = np.zeros((tr.length, N_COLS), np.uint8)
            for i, k in enumerate(GRID):
                lab[:, i] = tr.labels[k]
            out[n] = PTrack(n, tr.mel, lab, False)
    return out, splits


# ── Sampler ──────────────────────────────────────────────────────────────────


class PatternSampler:
    """Random chunks: `n_real` real + (batch - n_real) generated per batch
    (either pool may be empty), one length per batch from 1024..2048 frames,
    tempo augmentation +-`tempo_range` with consistently resampled labels."""

    def __init__(self, gen: list[PTrack], real: list[PTrack], batch_size: int = 16, n_real: int = 0,
                 min_len: int = 1024, max_len: int = 2048, tempo_range: float = 0.08, seed: int = 0, boost: float = 1.0) -> None:
        self.pools = {True: [t for t in gen if t.length >= 64], False: [t for t in real if t.length >= 64]}
        self.n_real = n_real if self.pools[False] else 0
        if not self.pools[True]:
            self.n_real = batch_size
        self.batch_size = batch_size
        self.width = max([N_ALL, *(t.lab.shape[1] for q in self.pools.values() for t in q)])  # distill.py adds columns
        self.cum = {}
        for key, pool in self.pools.items():
            if pool:
                # Scenario tracks (seed base 4: <genre>_004......) can be drawn more often.
                lengths = np.array([t.length * (boost if "_004" in t.name else 1.0) for t in pool], np.float64)
                self.cum[key] = np.cumsum(lengths / lengths.sum())
        self.lengths = list(range(min_len, max_len + 1, 256))
        self.tempo_range = tempo_range
        self.rng = random.Random(seed)

    def _pick(self, is_gen: bool) -> PTrack:
        """Length-weighted random track of one pool (uniform over frames)."""
        cum = self.cum[is_gen]
        return self.pools[is_gen][min(int(np.searchsorted(cum, self.rng.random())), len(cum) - 1)]

    def sample(self, device: torch.device) -> dict[str, torch.Tensor]:
        """One batch on `device`: mel (B, L, 80) float32, lab (B, L, K) uint8, is_gen (B,) bool."""
        length = self.rng.choice(self.lengths)
        rate = 1.0 + self.rng.uniform(-self.tempo_range, self.tempo_range) if self.tempo_range > 0 else 1.0
        src_len = max(16, int(round(length * rate / 32.0)) * 32)  # few shapes for MPS kernels
        mel = np.zeros((self.batch_size, src_len, 80), np.float16)
        lab = np.zeros((self.batch_size, src_len, self.width), np.uint8)
        lab[:, :, COL["state"]] = 4  # padding = silence
        is_gen = np.array([b >= self.n_real for b in range(self.batch_size)])
        for b in range(self.batch_size):
            tr = self._pick(bool(is_gen[b]))
            start = self.rng.randint(-src_len // 8, max(tr.length - src_len + src_len // 8, 0))
            start = max(0, min(start, max(tr.length - src_len, 0)))
            n = min(src_len, tr.length - start)
            mel[b, :n] = tr.mel[start : start + n]
            lab[b, :n, : tr.lab.shape[1]] = tr.lab[start : start + n]
        batch = {"mel": torch.from_numpy(mel).to(device).float(), "lab": torch.from_numpy(lab).to(device),
                 "is_gen": torch.from_numpy(is_gen).to(device)}
        return resample(batch, length)


def resample(batch: dict[str, torch.Tensor], out_len: int) -> dict[str, torch.Tensor]:
    """Tempo change: resamples a batch along time to `out_len` frames. Mel
    linearly; grid impulses move to their rounded new frame (none lost); all
    other label columns by nearest neighbour."""
    src_len = batch["mel"].shape[1]
    if src_len == out_len:
        return batch
    dev = batch["mel"].device
    scale = out_len / src_len
    mel = F.interpolate(batch["mel"].transpose(1, 2), size=out_len, mode="linear", align_corners=False).transpose(1, 2)
    src_idx = ((torch.arange(out_len, device=dev) + 0.5) / scale).long().clamp_max(src_len - 1)
    lab = batch["lab"][:, src_idx].clone()
    grid = torch.zeros(lab.shape[0], out_len, len(GRID), dtype=lab.dtype, device=dev)
    bi, ti, ci = torch.nonzero(batch["lab"][:, :, COL["grid"]] > 0, as_tuple=True)
    grid[bi, torch.round(ti.float() * scale).long().clamp_max(out_len - 1), ci] = 1
    lab[:, :, COL["grid"]] = grid
    return {"mel": mel, "lab": lab, "is_gen": batch["is_gen"]}


def iter_full_tracks(tracks: list[PTrack], device: torch.device, batch_size: int = 8, agc: bool = False):
    """Yields (tracks, mel batch) of full tracks, end-padded to a multiple of
    8 frames, grouped by length (causal model: padding never changes outputs).
    `agc`: pass every track through the live model's level normalisation first
    (runs trained with --agc)."""
    from gen.pattern.agc import agc_logmel

    order = sorted(tracks, key=lambda t: t.length)
    for i in range(0, len(order), batch_size):
        group = order[i : i + batch_size]
        tmax = ((max(t.length for t in group) + 7) // 8) * 8
        mel = np.zeros((len(group), tmax, 80), np.float32)
        for b, tr in enumerate(group):
            mel[b, : tr.length] = agc_logmel(tr.mel) if agc else tr.mel
        yield group, torch.from_numpy(mel).to(device)
