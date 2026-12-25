"""Filesystem layout of the sound library (shared by fetch, prep and loader).

Layout under the data root (default `data/gen/sounds/`):
    raw/<pack>/            downloaded archives / files (resumable, may be deleted)
    raw/<pack>/x/          extracted archive contents (untrusted data)
    samples/<pack>/...     preprocessed FLAC files (44.1 kHz, 24 bit, onset at 0)
    packs/<pack>.jsonl     per-pack manifest part (written atomically when done)
    manifest.jsonl         merged manifest of all finished packs (sorted by id)
"""

from __future__ import annotations

import os

# ── Roots ───────────────────────────────────────────────────────────────────

# Repo root = four levels above this file (src/training/gen/sounds/).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
DEFAULT_DATA_ROOT = os.path.join(REPO_ROOT, "data", "gen", "sounds")

# Target format of every preprocessed sample.
TARGET_SR = 44100


def data_root(root: str | None = None) -> str:
    """Absolute data root (env `GEN_SOUNDS_ROOT` overrides the default)."""
    if root:
        return os.path.abspath(root)
    return os.path.abspath(os.environ.get("GEN_SOUNDS_ROOT", DEFAULT_DATA_ROOT))


def raw_dir(pack: str, root: str | None = None) -> str:
    """Download directory of one pack."""
    return os.path.join(data_root(root), "raw", pack)


def samples_dir(pack: str, root: str | None = None) -> str:
    """Output directory of the preprocessed files of one pack."""
    return os.path.join(data_root(root), "samples", pack)


def pack_manifest(pack: str, root: str | None = None) -> str:
    """Per-pack manifest part (exists only when the pack finished)."""
    return os.path.join(data_root(root), "packs", f"{pack}.jsonl")


def manifest_path(root: str | None = None) -> str:
    """Merged manifest of all finished packs."""
    return os.path.join(data_root(root), "manifest.jsonl")
