"""Small CNN discriminator on beat-synchronous, timbre-normalised mel patches.

Input: 4 consecutive regular 4/4 bars x 16 positions x 80 mel bands (per-position
mean log mel, cached by extract.beat_sync_mel), each band z-normalised inside
the patch (removes the spectral envelope / mix balance = most of the timbre, keeps
the band's pattern over 4 bars). Patches use a stride of 2 bars.
Split: 80 / 20 by group hash (no artist / track in both). Classes balanced per
batch by sampling. Reports held-out balanced accuracy per patch and per track
(mean patch probability), pooled and per genre.
Budget: stops after `budget_s` seconds (default 8 min) or `max_epochs`.
Only ONE heavy MPS job may run on this machine: with device "auto" the CNN uses
MPS only if no other training process is running (`ps`), else CPU.
"""

from __future__ import annotations

import hashlib
import subprocess
import time

import numpy as np

from gen.realism.dataset import Side

PATCH_BARS = 4
STRIDE_BARS = 2

# ── Data ─────────────────────────────────────────────────────────────────────


def patches(side: Side, label: int, max_per_track: int = 24) -> tuple[np.ndarray, list]:
    """(N, 80, 64) float32 patches and per-patch (label, group, track, genre)."""
    xs, meta = [], []
    for r in side.rows:
        p = r.patch
        if p is None or len(p) < PATCH_BARS:
            continue
        starts = list(range(0, len(p) - PATCH_BARS + 1, STRIDE_BARS))
        if len(starts) > max_per_track:  # even coverage of long tracks
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_per_track).astype(int)]
        for s in starts:
            x = p[s : s + PATCH_BARS].astype(np.float32).reshape(-1, p.shape[-1]).T  # (80, 64)
            x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 0.1)
            xs.append(x)
            meta.append((label, r.group, r.key, r.genres[0] if r.genres else ""))
    return (np.stack(xs) if xs else np.zeros((0, 80, 64), np.float32)), meta


def other_training_running() -> bool:
    """True when another (heavy) training process is visible in `ps`."""
    try:
        ps = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return True
    return any(("train" in line and "python" in line.lower() and "realism" not in line) for line in ps.splitlines())


def pick_device(device: str) -> str:
    """Resolves "auto" to mps (if free) or cpu."""
    import torch

    if device == "auto":
        return "mps" if torch.backends.mps.is_available() and not other_training_running() else "cpu"
    return device


# ── Model ────────────────────────────────────────────────────────────────────


def make_model():
    """Three conv blocks + global pooling (~25k parameters)."""
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(1, 16), block(16, 32), block(32, 48), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(48, 1))


# ── Training ─────────────────────────────────────────────────────────────────


def run_cnn(a: Side, b: Side, device: str = "auto", budget_s: float = 480.0, max_epochs: int = 20, seed: int = 0) -> dict:
    """Trains on side a (label 1) vs side b (label 0); held-out accuracies."""
    import torch

    xa, ma = patches(a, 1)
    xb, mb = patches(b, 0)
    if len(xa) < 50 or len(xb) < 50:
        return {"skipped": f"too few patches ({len(xa)} vs {len(xb)})"}
    X = np.concatenate([xa, xb])
    meta = ma + mb
    y = np.array([m[0] for m in meta], dtype=np.float32)
    val = np.array([int(hashlib.md5(m[1].encode()).hexdigest()[:8], 16) % 5 == 0 for m in meta])
    if val.sum() == 0 or (~val).sum() == 0 or len(np.unique(y[val])) < 2:
        return {"skipped": "degenerate split"}
    dev = pick_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    tr1, tr0 = np.where(~val & (y == 1))[0], np.where(~val & (y == 0))[0]
    per_epoch = 2 * max(len(tr1), len(tr0))
    t0 = time.time()
    best = {"val_patch_acc": -1.0}
    epochs = 0
    Xv = torch.from_numpy(X[val][:, None]).to(dev)
    for ep in range(max_epochs):
        model.train()
        for _ in range(max(1, per_epoch // 128)):
            idx = np.concatenate([rng.choice(tr1, 64), rng.choice(tr0, 64)])
            xb_ = torch.from_numpy(X[idx][:, None]).to(dev)
            yb_ = torch.from_numpy(y[idx]).to(dev)
            opt.zero_grad()
            lossf(model(xb_).squeeze(1), yb_).backward()
            opt.step()
        epochs = ep + 1
        model.eval()
        with torch.no_grad():
            pv = torch.cat([torch.sigmoid(model(Xv[i : i + 512])).squeeze(1) for i in range(0, len(Xv), 512)]).cpu().numpy()
        res = _evaluate(pv, y[val], [meta[i] for i in np.where(val)[0]])
        if res["val_patch_acc"] > best["val_patch_acc"]:
            best = res
        if time.time() - t0 > budget_s:
            break
    best.update({"device": dev, "epochs": epochs, "seconds": round(time.time() - t0, 1),
                 "n_patches": {"a": int(len(xa)), "b": int(len(xb)), "val": int(val.sum())}})
    return best


def _evaluate(p: np.ndarray, y: np.ndarray, meta: list) -> dict:
    """Balanced accuracy per patch, per track (mean prob) and per genre.
    Note: the best epoch is selected on this held-out set (slightly optimistic)."""

    def bacc(pp, yy):
        ok1 = (pp[yy == 1] > 0.5).mean() if (yy == 1).any() else np.nan
        ok0 = (pp[yy == 0] <= 0.5).mean() if (yy == 0).any() else np.nan
        return float(np.nanmean([ok1, ok0]))

    tracks: dict[str, list] = {}
    for pi, yi, m in zip(p, y, meta):
        tracks.setdefault(m[2], [yi, m[3], []])[2].append(pi)
    tp = np.array([np.mean(v[2]) for v in tracks.values()])
    ty = np.array([v[0] for v in tracks.values()])
    genres = {}
    for g in sorted({m[3] for m in meta}):
        k = np.array([m[3] == g for m in meta])
        if len(np.unique(y[k])) == 2:
            genres[g] = bacc(p[k], y[k])
    return {"val_patch_acc": bacc(p, y), "val_track_acc": bacc(tp, ty), "per_genre_patch_acc": genres}
