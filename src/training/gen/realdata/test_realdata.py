"""Offline tests for the realdata helpers (no network)."""

import io
import zipfile

import pandas as pd

from gen.realdata.fma_rules import bucket_tier, licence_allowed, licence_family
from gen.realdata.select_fma import assign_split
from gen.realdata.zip_remote import Member, fetch_member, locate_central_directory, parse_central_directory


class BytesReader:
    """Stand-in for RangeReader backed by an in-memory archive."""

    def __init__(self, blob: bytes):
        self.blob = blob

    def size(self) -> int:
        return len(self.blob)

    def read(self, start: int, length: int) -> bytes:
        return self.blob[start : start + length]


def _make_zip(method: int) -> tuple[bytes, dict[str, bytes]]:
    """Small archive with zip64 records forced (like fma_full.zip)."""
    files = {"a/x.mp3": b"hello" * 1000, "a/y.mp3": bytes(range(256)) * 50}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=method, allowZip64=True) as z:
        for name, data in files.items():
            with z.open(name, "w", force_zip64=True) as f:
                f.write(data)
    return buf.getvalue(), files


def _members(blob: bytes) -> list[Member]:
    tail = blob[-65558:]
    off, size, n = locate_central_directory(tail, len(blob))
    members = parse_central_directory(blob[off : off + size])
    assert len(members) == n
    return members


def test_roundtrip_all_methods():
    for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2):
        blob, files = _make_zip(method)
        reader = BytesReader(blob)
        for m in _members(blob):
            data, crc = fetch_member(reader, m)
            assert data == files[m.name]
            assert crc == m.crc32


def test_licences():
    assert licence_allowed("http://creativecommons.org/licenses/by-nc-sa/3.0/us/")
    assert licence_allowed("http://creativecommons.org/licenses/by/4.0/")
    assert licence_allowed("http://creativecommons.org/publicdomain/zero/1.0/")
    assert not licence_allowed("http://creativecommons.org/licenses/by-nc-nd/3.0/")
    assert not licence_allowed("http://creativecommons.org/licenses/by-nd/4.0/")
    assert not licence_allowed("http://freemusicarchive.org/FMA_License")
    assert not licence_allowed("http://creativecommons.org/licenses/sampling+/1.0/")
    assert licence_family("http://creativecommons.org/licenses/by-sa/3.0/") == "by-sa"


def test_tiers():
    assert bucket_tier("house", {182, 15}) == 0
    assert bucket_tier("house", {182, 11}) == 1  # + Disco
    assert bucket_tier("house", {182, 181}) is None  # house + techno: ambiguous
    assert bucket_tier("dnb", {337, 236}) is None  # + IDM excluded
    assert bucket_tier("band", {66, 25}) == 1
    assert bucket_tier("pop", {12}) is None


def test_split_artist_disjoint_and_balanced():
    sel = pd.DataFrame({"bucket": ["x"] * 10, "artist_id": [1, 1, 2, 3, 3, 4, 5, 6, 7, 8]})
    split = assign_split(sel, seed=1)
    sel["split"] = split
    assert (sel.groupby("artist_id").split.nunique() == 1).all()
    counts = sel.split.value_counts()
    assert abs(counts.get("a", 0) - counts.get("b", 0)) <= 2
