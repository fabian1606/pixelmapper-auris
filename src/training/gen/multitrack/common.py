"""Paths and small helpers shared by the multitrack package (workstream Y)."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "data" / "gen" / "multitrack"
RAW = OUT / "raw"  # downloads, one folder per source
CATALOG = OUT / "catalog.json"  # every usable song: stems, mix, licence (catalog.py)
STEMS = OUT / "stems"  # <song>.npz frame levels + rhythm / pitch features per stem (features_stems.py)
BEATS = OUT / "beats"  # <song>.json beats / downbeats of the mix
LABELS = OUT / "labels"  # <song>.json events (label.py)
MEL = OUT / "mel"  # <song>.npz model input of the mix
PLOTS = OUT / "plots"
SPLIT = OUT / "split.json"  # fixed train / held-out split by song and artist
LOGS = REPO / "data" / "gen" / "logs"
USER_AGENT = "range-fetch/1.0"  # generic on purpose: no personal data in requests


def slug(text: str) -> str:
    """Lower-case file-system name ("BKS - Too Much" -> "bks-too-much")."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def write_json(path: Path, obj: object) -> None:
    """Atomic JSON write (tmp + rename), so an interrupted step never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def analyze_on_path() -> None:
    """Makes src/training/analyze importable (read-only reuse of fma_zip.py)."""
    p = str(REPO / "src" / "training" / "analyze")
    if p not in sys.path:
        sys.path.append(p)  # append: its module names must not shadow ours
