"""Shared paths and the read-only bridge to src/training/train/.

The probe reuses the training code of the live model (features, data, metrics,
losses, model building blocks) by putting src/training/train on sys.path;
those files are never modified from here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Unsupported MPS ops fall back to CPU (must be set before torch is imported).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# ── Paths ────────────────────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[4]
TRAIN_CODE = REPO / "src" / "training" / "train"
HARMONIX_CACHE = REPO / "data" / "train" / "cache"
PROBE_DATA = REPO / "data" / "gen" / "probe"
GEN_CACHES = PROBE_DATA / "cache"  # one sub-folder per converted generated set
RUNS = PROBE_DATA / "runs"
FIXTURE = PROBE_DATA / "fixture"  # synthetic click-track set for pipeline tests

FPS = 22050.0 / 1024.0  # frame rate of the cache (frame i <-> time i / FPS)
HEADS = ("beat", "downbeat", "boundary")  # the only tasks the probe learns

# Read-only import of the live-model training code (features, data, metrics, ...).
if str(TRAIN_CODE) not in sys.path:
    sys.path.insert(0, str(TRAIN_CODE))
