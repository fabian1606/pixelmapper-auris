"""Reader for a split zip archive (name.z01 ... name.zNN + name.zip) without external tools.

The last part (name.zip) holds the index of all members; every member records the part
("disk") it starts in and its offset there. Members can therefore be extracted, and
verified by their CRC-32, as soon as the parts they span are present.
"""
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass

EOCD_SIG, CDIR_SIG, LOCAL_SIG = b"PK\x05\x06", b"PK\x01\x02", b"PK\x03\x04"


@dataclass
class Member:
    """One archive member as described by the central directory."""

    name: str
    method: int  # 0 = stored, 8 = deflate
    crc32: int
    compressed_size: int
    size: int
    disk: int  # 0-based index of the part the member starts in
    offset: int  # offset of the local header inside that part


def read_index(last_part: str) -> tuple[list[Member], int]:
    """Members and the number of parts (including the final .zip) according to the archive itself."""
    with open(last_part, "rb") as f:
        data = f.read()
    pos = data.rfind(EOCD_SIG)
    if pos < 0:
        raise ValueError("no end-of-central-directory record")
    this_disk, cd_disk, _n_here, n_total, cd_size, cd_offset = struct.unpack("<HHHHII", data[pos + 4:pos + 20])
    if cd_disk != this_disk:
        raise ValueError("central directory spans parts; not supported")
    members, p = [], cd_offset
    for _ in range(n_total):
        if data[p:p + 4] != CDIR_SIG:
            raise ValueError("broken central directory")
        (_vm, _vn, flags, method, _t, _d, crc, csize, usize, nlen, elen, clen, disk, _ia, _ea,
         offset) = struct.unpack("<HHHHHHIIIHHHHHII", data[p + 4:p + 46])
        raw = data[p + 46:p + 46 + nlen]
        name = raw.decode("utf-8" if flags & 0x800 else "cp437")
        members.append(Member(name, method, crc, csize, usize, disk, offset))
        p += 46 + nlen + elen + clen
    return members, this_disk + 1


def part_paths(last_part: str, n_parts: int) -> list[str]:
    """Paths of all parts in archive order: .z01 ... .z(N-1), then the .zip itself."""
    base = last_part[:-4]
    return [f"{base}.z{i:02d}" for i in range(1, n_parts)] + [last_part]


class SplitZip:
    """Random access to the members of a split archive."""

    def __init__(self, last_part: str):
        self.members, self.n_parts = read_index(last_part)
        self.parts = part_paths(last_part, self.n_parts)
        self.sizes = [os.path.getsize(p) if os.path.exists(p) else None for p in self.parts]

    def _read(self, disk: int, offset: int, n: int) -> bytes:
        """Read n bytes starting in part `disk`, continuing into the following parts."""
        out = bytearray()
        while n > 0:
            if disk >= len(self.parts) or self.sizes[disk] is None:
                raise FileNotFoundError(self.parts[min(disk, len(self.parts) - 1)])
            with open(self.parts[disk], "rb") as f:
                f.seek(offset)
                chunk = f.read(n)
            out += chunk
            n -= len(chunk)
            disk, offset = disk + 1, 0
        return bytes(out)

    def available(self, m: Member) -> bool:
        """True when every part the member touches is on disk."""
        try:
            self.read(m, verify=False, probe=True)
            return True
        except FileNotFoundError:
            return False

    def read(self, m: Member, verify: bool = True, probe: bool = False) -> bytes:
        """Content of a member; raises ValueError when the CRC-32 does not match."""
        head = self._read(m.disk, m.offset, 30)
        if head[:4] != LOCAL_SIG:
            raise ValueError(f"no local header for {m.name}")
        nlen, elen = struct.unpack("<HH", head[26:30])
        start = m.offset + 30 + nlen + elen
        # Walk to the part in which the data starts (headers may cross a part border).
        disk = m.disk
        while self.sizes[disk] is not None and start >= self.sizes[disk]:
            start -= self.sizes[disk]
            disk += 1
        if probe:
            # Only check that the parts exist: read the last byte.
            end_disk, end = disk, start + max(m.compressed_size - 1, 0)
            while True:
                if end_disk >= len(self.parts) or self.sizes[end_disk] is None:
                    raise FileNotFoundError(self.parts[min(end_disk, len(self.parts) - 1)])
                if end < self.sizes[end_disk]:
                    return b""
                end -= self.sizes[end_disk]
                end_disk += 1
        raw = self._read(disk, start, m.compressed_size)
        data = raw if m.method == 0 else zlib.decompress(raw, -15)
        if verify and (zlib.crc32(data) & 0xFFFFFFFF) != m.crc32:
            raise ValueError(f"CRC mismatch for {m.name}")
        return data
