"""Read members of a huge remote zip (zip64) via HTTP range requests.

Only the central directory and the selected members are transferred, never the
whole archive. Pure stdlib (urllib, struct, zlib, bz2) so it runs anywhere.

Layout reminder (PKWARE APPNOTE):
  [local header 30 B + name + extra][data] ... [central directory] [zip64 EOCD] [zip64 locator] [EOCD]
"""

from __future__ import annotations

import bz2
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from typing import Callable

# ── Constants ────────────────────────────────────────────────────────────────

SIG_LOCAL = 0x04034B50
SIG_CENTRAL = 0x02014B50
SIG_EOCD = b"PK\x05\x06"
SIG_Z64_LOCATOR = b"PK\x06\x07"
SIG_Z64_EOCD = 0x06064B50
USER_AGENT = "research-fetch/1.0 (range reader)"
TAIL_BYTES = 65536 + 22  # max EOCD comment + EOCD record
LOCAL_EXTRA_MARGIN = 1024  # over-fetch so header + data usually fit one request


@dataclass(frozen=True)
class Member:
    """One central-directory entry (sizes / offset already zip64-resolved)."""

    name: str
    method: int
    crc32: int
    csize: int
    usize: int
    offset: int


# ── HTTP ─────────────────────────────────────────────────────────────────────


class RangeReader:
    """Fetch byte ranges of one URL with retry + exponential backoff."""

    def __init__(self, url: str, retries: int = 6, timeout: float = 120.0):
        self.url = url
        self.retries = retries
        self.timeout = timeout
        self._size: int | None = None

    def size(self) -> int:
        """Total length of the remote object (HEAD request, cached)."""
        if self._size is None:
            req = urllib.request.Request(self.url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with self._retry(lambda: urllib.request.urlopen(req, timeout=self.timeout)) as resp:
                if resp.headers.get("Accept-Ranges", "").lower() != "bytes":
                    raise RuntimeError(f"server does not advertise byte ranges for {self.url}")
                self._size = int(resp.headers["Content-Length"])
        return self._size

    def read(self, start: int, length: int) -> bytes:
        """Return exactly `length` bytes starting at `start` (inclusive range)."""
        if length <= 0:
            return b""
        end = start + length - 1

        def fetch() -> bytes:
            req = urllib.request.Request(
                self.url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"expected 206 Partial Content, got {resp.status}")
                data = resp.read()
            if len(data) != length:
                raise IOError(f"short read {len(data)} != {length} at {start}")
            return data

        return self._retry(fetch)

    def _retry(self, fn: Callable):
        """Run fn, retrying transient network errors with backoff (2, 4, 8 ... s)."""
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as exc:
                # 4xx other than 408/429 are permanent: do not hammer the server
                code = getattr(exc, "code", None)
                if code is not None and 400 <= code < 500 and code not in (408, 429):
                    raise
                if attempt == self.retries:
                    raise
                wait = min(2 ** (attempt + 1), 120)
                print(f"[zip_remote] retry {attempt + 1}/{self.retries} in {wait}s: {exc}", flush=True)
                time.sleep(wait)
        raise AssertionError("unreachable")


# ── Central directory ────────────────────────────────────────────────────────


def locate_central_directory(tail: bytes, total_size: int) -> tuple[int, int, int]:
    """Return (cd_offset, cd_size, n_entries) from the archive tail (zip64-aware)."""
    i = tail.rfind(SIG_EOCD)
    if i < 0:
        raise ValueError("EOCD not found")
    _, _, _, _, n_entries, cd_size, cd_offset, _ = struct.unpack("<4s4H2LH", tail[i : i + 22])
    if 0xFFFFFFFF in (cd_size, cd_offset) or n_entries == 0xFFFF:
        j = tail.rfind(SIG_Z64_LOCATOR, 0, i)
        if j < 0:
            raise ValueError("zip64 locator missing")
        _, _, z64_eocd_off, _ = struct.unpack("<4sLQL", tail[j : j + 20])
        k = z64_eocd_off - (total_size - len(tail))  # position inside the tail buffer
        sig, _, _, _, _, _, _, n_entries, cd_size, cd_offset = struct.unpack("<LQ2H2L4Q", tail[k : k + 56])
        if sig != SIG_Z64_EOCD:
            raise ValueError("bad zip64 EOCD signature")
    return cd_offset, cd_size, n_entries


def parse_central_directory(cd: bytes) -> list[Member]:
    """Parse all central-directory entries, resolving zip64 extra fields."""
    out: list[Member] = []
    pos = 0
    while pos + 46 <= len(cd):
        (sig, _, _, _, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, offset) = struct.unpack(
            "<L4H2H3L5H2L", cd[pos : pos + 46]
        )
        if sig != SIG_CENTRAL:
            break
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "replace")
        extra = cd[pos + 46 + nlen : pos + 46 + nlen + elen]
        usize, csize, offset = _apply_zip64_extra(extra, usize, csize, offset)
        out.append(Member(name, method, crc, csize, usize, offset))
        pos += 46 + nlen + elen + clen
    return out


def _apply_zip64_extra(extra: bytes, usize: int, csize: int, offset: int) -> tuple[int, int, int]:
    """Replace 0xFFFFFFFF placeholders with the 64-bit values of extra field 0x0001."""
    p = 0
    while p + 4 <= len(extra):
        hid, hlen = struct.unpack("<2H", extra[p : p + 4])
        if hid == 0x0001:
            vals = extra[p + 4 : p + 4 + hlen]
            q = 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack("<Q", vals[q : q + 8])[0]
                q += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack("<Q", vals[q : q + 8])[0]
                q += 8
            if offset == 0xFFFFFFFF:
                offset = struct.unpack("<Q", vals[q : q + 8])[0]
            break
        p += 4 + hlen
    return usize, csize, offset


def read_index(reader: RangeReader) -> list[Member]:
    """Download + parse the central directory of the remote archive."""
    total = reader.size()
    tail_len = min(TAIL_BYTES, total)
    tail = reader.read(total - tail_len, tail_len)
    cd_offset, cd_size, n_entries = locate_central_directory(tail, total)
    members = parse_central_directory(reader.read(cd_offset, cd_size))
    if len(members) != n_entries:
        raise ValueError(f"parsed {len(members)} entries, EOCD says {n_entries}")
    return members


# ── Member extraction ────────────────────────────────────────────────────────


def fetch_member(reader: RangeReader, m: Member) -> tuple[bytes, int]:
    """Download one member, decompress it and return (data, crc32_of_data)."""
    want = 30 + len(m.name.encode()) + LOCAL_EXTRA_MARGIN + m.csize
    buf = reader.read(m.offset, min(want, reader.size() - m.offset))
    sig, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<L5H3L2H", buf[:30])
    if sig != SIG_LOCAL:
        raise ValueError(f"bad local header signature for {m.name}")
    start = 30 + nlen + elen
    raw = buf[start : start + m.csize]
    if len(raw) < m.csize:  # local extra larger than the margin: fetch the rest
        raw += reader.read(m.offset + start + len(raw), m.csize - len(raw))
    data = decompress(raw, method)
    return data, zlib.crc32(data) & 0xFFFFFFFF


def decompress(raw: bytes, method: int) -> bytes:
    """Decode stored (0), deflate (8) or bzip2 (12) member data."""
    if method == 0:
        return raw
    if method == 8:
        return zlib.decompress(raw, -15)
    if method == 12:
        return bz2.decompress(raw)
    raise ValueError(f"unsupported zip compression method {method}")
