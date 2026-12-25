"""Repairs a damaged download of a zip with stored checksums: finds the broken members and fetches only their byte ranges again.

Usage (repo root): $PY src/training/gen/pattern/zip_repair.py <file.zip> <url> [--check]
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import zipfile

BLOCK = 1 << 20


def fetch(url: str, a: int, z: int) -> bytes:
    """Bytes a..z-1 of the file on the server."""
    for _ in range(6):
        r = subprocess.run(["curl", "-sSL", "--retry", "5", "-r", f"{a}-{z - 1}", url], capture_output=True)
        if len(r.stdout) == z - a:
            return r.stdout
    raise RuntimeError(f"range {a}-{z} did not arrive")


def broken(path: str) -> list[zipfile.ZipInfo]:
    """Members whose content does not match its checksum."""
    out = []
    with zipfile.ZipFile(path) as box:
        for m in box.infolist():
            try:
                with box.open(m) as f:
                    while f.read(BLOCK):
                        pass
            except Exception:  # bad header, bad data or bad checksum
                out.append(m)
    return out


def main() -> int:
    """CLI entry point."""
    path, url = sys.argv[1:3]
    head = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True).stdout.lower()
    size = int([line.split(":")[1] for line in head.splitlines() if line.startswith("content-length")][-1])
    have = os.path.getsize(path)
    print(f"[repair] {have} bytes here, {size} on the server")
    if "--check" not in sys.argv:
        with open(path, "r+b") as f:  # the list of contents at the end first
            f.truncate(size) if have > size else None
            tail = min(4 * BLOCK, size)
            f.seek(size - tail)
            f.write(fetch(url, size - tail, size))
    bad = broken(path)
    with zipfile.ZipFile(path) as box:
        starts = sorted(m.header_offset for m in box.infolist()) + [size]
        total = len(starts) - 1
    print(f"[repair] {len(bad)} of {total} members are damaged, {sum(m.compress_size for m in bad) >> 20} MB")
    if "--check" in sys.argv:
        return 0
    with open(path, "r+b") as f:
        for i, m in enumerate(bad, 1):
            a = m.header_offset
            z = next(s for s in starts if s > a)
            for p in range(a, z, 16 * BLOCK):
                q = min(p + 16 * BLOCK, z)
                data = fetch(url, p, q)
                f.seek(p)
                f.write(data)
            print(f"[repair] {i}/{len(bad)} {m.filename}", flush=True)
    print(f"[repair] still damaged: {len(broken(path))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
