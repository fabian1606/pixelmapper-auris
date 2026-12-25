"""Read single members of a remote zip with HTTP Range requests (no full download).

Used to look at the Raveform track list (a few MB of metadata inside a 479 MB zip).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

from gen.extref.common import USER_AGENT


class RangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP; every read is one Range request (with a small cache)."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.url  # follow the redirect once, reuse the final address

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i: int) -> bytes:
        """Fetch block i (block-aligned so neighbouring reads share requests)."""
        if i not in self.cache:
            a, b = i * self.block, min(self.size, (i + 1) * self.block) - 1
            req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                self.cache[i] = r.read()
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            i, o = divmod(self.pos, self.block)
            chunk = self._block(i)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    """ZipFile over a remote URL; listing costs one or two small requests."""
    return zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20))
