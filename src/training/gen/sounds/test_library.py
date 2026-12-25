"""Tests of the sound library: loader API on a synthetic library, plus
consistency checks of the real manifest (skipped when no data exists).

Run: $PY -m pytest src/training/gen/sounds -q
Set GEN_SOUNDS_FULL_CHECK=1 to hash / onset-check every file instead of a
deterministic sample of 300.
"""

from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.score import DRUM_ROLES  # noqa: E402
from gen.sounds.download import file_hash  # noqa: E402
from gen.sounds.library import PITCHED, SampleLibrary  # noqa: E402
from gen.sounds.paths import data_root, manifest_path  # noqa: E402

ALLOWED_LICENCES = {"CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "Public-Domain", "CC-BY-SA-4.0"}
REQUIRED = (
    "id", "path", "role", "kit", "style", "source_pack", "original_file", "licence", "licence_url",
    "attribution", "source_url", "sha256", "sr", "channels", "duration_s", "onset_offset_s",
    "peak_db", "loudness", "pitch_midi", "velocity_layer",
)


# ── Synthetic library ───────────────────────────────────────────────────────


def _write(root: str, rel: str, x: np.ndarray, sr: int = 44100) -> str:
    """Write a FLAC under root and return its sha256."""
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, x, sr, subtype="PCM_24", format="FLAC")
    return file_hash(path)


def _row(**kw) -> dict:
    """Manifest row with defaults for the required fields."""
    base = dict(
        kit=None, style=None, source_pack="t", original_file="x.wav", licence="CC0-1.0",
        licence_url="u", attribution="a", source_url="s", sr=44100, channels=1,
        duration_s=0.1, onset_offset_s=0.0, peak_db=-1.0, loudness=-10.0,
        pitch_midi=None, velocity_layer=None,
    )
    base.update(kw)
    return base


@pytest.fixture()
def tiny(tmp_path):
    """A 4-sample library: two kicks in two kits, one snare, a 2-zone piano."""
    root = str(tmp_path)
    t = np.arange(4410) / 44100
    hit = (np.exp(-t * 30) * np.sin(2 * np.pi * 60 * t)).astype(np.float32)
    rows = []
    for sid, role, kit, style in (
        ("b/kick1", "kick", "b:k", "electronic-808"),
        ("a/kick1", "kick", "a:k", "acoustic"),
        ("a/snare1", "snare", "a:k", "acoustic"),
    ):
        rel = f"samples/{sid}.flac"
        rows.append(_row(id=sid, path=rel, role=role, kit=kit, style=style, sha256=_write(root, rel, hit)))
    for i, (p, v) in enumerate(((60, 0), (60, 1), (72, 0))):
        rel = f"samples/p/{i}.flac"
        rows.append(_row(id=f"p/{i}", path=rel, role=PITCHED, family="piano", instrument="p", pitch_midi=p,
                         velocity_layer=v, n_velocity_layers=2, sha256=_write(root, rel, np.stack([hit, hit], 1))))
    with open(manifest_path(root), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return root


def test_empty_library(tmp_path):
    lib = SampleLibrary(str(tmp_path))
    assert len(lib) == 0 and lib.roles() == [] and lib.kits() == {} and lib.instruments() == []
    assert lib.list("kick") == []


def test_listing_sorted_and_filtered(tiny):
    lib = SampleLibrary(tiny)
    assert [s.id for s in lib.list("kick")] == ["a/kick1", "b/kick1"]
    assert [s.id for s in lib.list("kick", style="acoustic")] == ["a/kick1"]
    assert lib.roles() == ["kick", PITCHED, "snare"]
    assert lib.kits() == {"a:k": {"kick": ["a/kick1"], "snare": ["a/snare1"]}, "b:k": {"kick": ["b/kick1"]}}
    assert list(lib.kits(style="electronic-808")) == ["b:k"]


def test_instruments_and_zones(tiny):
    lib = SampleLibrary(tiny)
    (inst,) = lib.instruments(family="piano")
    assert inst.n_velocity_layers == 2 and inst.pitch_range == (60, 72)
    assert inst.zone_for(61, vel=0.9).sample_id == "p/1"
    assert inst.zone_for(61, vel=0.1).sample_id == "p/0"
    assert inst.zone_for(70).sample_id == "p/2"
    assert lib.instruments(family="bass") == []


def test_load_shape_cache_resample(tiny):
    lib = SampleLibrary(tiny, cache_mb=1)
    x = lib.load("a/kick1")
    assert x.dtype == np.float32 and x.shape == (4410, 2) and not x.flags.writeable
    assert lib.load("a/kick1") is x  # cached
    y = lib.load("a/kick1", sr=22050)
    assert y.shape[1] == 2 and abs(len(y) - 2205) <= 2


# ── Real manifest ───────────────────────────────────────────────────────────

_REAL = manifest_path(data_root())
_rows = [json.loads(line) for line in open(_REAL)] if os.path.exists(_REAL) else []
real = pytest.mark.skipif(not _rows, reason="no real library downloaded")


def _subset() -> list[dict]:
    """All rows, or a deterministic sample of 300."""
    if os.environ.get("GEN_SOUNDS_FULL_CHECK") == "1" or len(_rows) <= 300:
        return _rows
    return random.Random(0).sample(_rows, 300)


@real
def test_manifest_fields_and_roles():
    ids = [r["id"] for r in _rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert ids == sorted(ids), "manifest not sorted by id"
    for r in _rows:
        missing = [k for k in REQUIRED if k not in r]
        assert not missing, (r["id"], missing)
        assert r["role"] in DRUM_ROLES or r["role"] == PITCHED, r["id"]
        assert r["licence"] in ALLOWED_LICENCES, (r["id"], r["licence"])
        assert r["sr"] == 44100 and r["channels"] in (1, 2)
        if r["role"] == PITCHED:
            assert isinstance(r["pitch_midi"], int) and r["instrument"] and r["family"], r["id"]
            assert 0 <= (r["velocity_layer"] or 0) < (r["n_velocity_layers"] or 1), r["id"]
        else:
            assert r["kit"] and r["style"], r["id"]


@real
def test_files_hash_and_onset():
    root = data_root()
    for r in _subset():
        path = os.path.join(root, r["path"])
        assert os.path.exists(path), r["id"]
        assert file_hash(path) == r["sha256"], f"sha256 mismatch: {r['id']}"
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        a = np.abs(x).max(axis=1)
        head = a[: int(0.005 * sr)].max()
        assert head >= a.max() * 10 ** (-41 / 20), f"no energy in the first 5 ms: {r['id']}"
        assert abs(len(x) / sr - r["duration_s"]) < 1e-3, r["id"]


@real
def test_library_view_of_real_data():
    lib = SampleLibrary()
    assert len(lib) == len(_rows)
    for inst in lib.instruments():
        assert inst.zones, inst.id
    for kit, roles in lib.kits().items():
        assert all(r in DRUM_ROLES for r in roles), kit
