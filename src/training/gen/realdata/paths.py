"""Filesystem layout of workstream D (all data under the gitignored data/gen/)."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
FMA_META = REPO / "data/train/v2/fma/meta/fma_metadata"  # read-only input
REAL_FMA = REPO / "data/gen/real/fma"
AUDIO_DIR = REAL_FMA / "audio"
CACHE_DIR = REAL_FMA / "cache"
INDEX_CSV = CACHE_DIR / "fma_full_index.csv"  # central directory of fma_full.zip
SELECTION_CSV = REAL_FMA / "selection.csv"
STATE_JSONL = REAL_FMA / "fetch_state.jsonl"  # one verified result per line (append-only)
MANIFEST_CSV = REAL_FMA / "manifest.csv"
PLAUSIBILITY_CSV = REAL_FMA / "plausibility.csv"
LOG_DIR = REPO / "data/gen/logs"

FMA_FULL_URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"  # from the FMA README (checked 2026-12-19)
