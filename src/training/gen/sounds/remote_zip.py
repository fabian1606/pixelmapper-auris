"""Extract selected members of a remote zip via HTTP Range requests.

Large sample packs (drum kits with many microphone channels, 0.5-1.5 GB)
often need only a fraction of their files. `extract_members` reads the zip's
central directory over HTTP Range requests and downloads only the wanted
members (CRC-checked by `zipfile`, written atomically, skipped when present).
Works with any server that honours Range (GitHub release assets, archive.org,
Zenodo); redirects (signed URLs that expire) are re-resolved on errors.
"""

from __future__ import annotations

import io
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import requests

from gen.sounds.download import USER_AGENT

BLOCK = 1 << 20  # read granularity (bytes per Range request)


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (small block cache)."""

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._resolve()
        self.pos = 0
        self._cache: dict[int, bytes] = {}

    def _resolve(self) -> None:
        """Follow redirects once; remember final URL and total size."""
        r = self.session.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60, allow_redirects=True)
        if r.status_code != 206:
            raise RuntimeError(f"server does not support Range: {self.url} ({r.status_code})")
        self.final_url = r.url
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, idx: int) -> bytes:
        """One cached BLOCK-sized chunk (retries, re-resolving expired URLs)."""
        if idx in self._cache:
            return self._cache[idx]
        lo, hi = idx * BLOCK, min(self.size, (idx + 1) * BLOCK) - 1
        for attempt in range(6):
            try:
                r = self.session.get(self.final_url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == hi - lo + 1:
                    break
                if r.status_code in (401, 403, 404, 410):
                    self._resolve()  # signed redirect URL expired
            except requests.RequestException as exc:
                print(f"[remote-zip] {exc!r}, retry {attempt + 1}")
            time.sleep(min(30, 3 * (attempt + 1)))
        else:
            raise RuntimeError(f"range read failed: {self.url} [{lo}-{hi}]")
        if len(self._cache) > 64:  # bound memory (~64 MB per open file)
            self._cache.pop(next(iter(self._cache)))
        self._cache[idx] = r.content
        return r.content

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, BLOCK)
            chunk = self._block(idx)[off : off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def list_members(url: str) -> list[zipfile.ZipInfo]:
    """Central directory entries of a remote zip."""
    with zipfile.ZipFile(HttpRangeFile(url)) as zf:
        return zf.infolist()


def extract_members(
    url: str, out_dir: str, want: Callable[[str], bool], threads: int = 4
) -> list[str]:
    """Download the wanted members of a remote zip into `out_dir` (resumable).

    Returns the extracted relative paths. Unsafe paths are skipped; each
    member is CRC-checked by zipfile and written via tmp + rename.
    """
    from gen.sounds.download import _safe_target

    infos = [i for i in list_members(url) if not i.is_dir() and want(i.filename)]
    names = [i.filename for i in infos if _safe_target(out_dir, i.filename)]
    todo = [
        i for i in infos
        if _safe_target(out_dir, i.filename)
        and not (os.path.exists(_safe_target(out_dir, i.filename)) and os.path.getsize(_safe_target(out_dir, i.filename)) == i.file_size)
    ]
    total = sum(i.compress_size for i in todo)
    print(f"[remote-zip] {len(todo)}/{len(infos)} members to fetch, {total / 1e6:.0f} MB", flush=True)
    local = threading.local()
    done = [0]

    def one(info: zipfile.ZipInfo) -> None:
        """Extract one member with a per-thread zip handle."""
        if not hasattr(local, "zf"):
            local.zf = zipfile.ZipFile(HttpRangeFile(url))
        target = _safe_target(out_dir, info.filename)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + ".part"
        with local.zf.open(info) as src, open(tmp, "wb") as dst:
            while True:
                block = src.read(BLOCK)
                if not block:
                    break
                dst.write(block)
        os.replace(tmp, target)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"[remote-zip] {done[0]}/{len(todo)}", flush=True)

    # Contiguous offset-sorted slices: each thread reads sequential ranges.
    todo.sort(key=lambda i: i.header_offset)
    step = -(-len(todo) // threads) if todo else 1
    chunks = [todo[k : k + step] for k in range(0, len(todo), step)]
    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(lambda lst: [one(i) for i in lst], chunks))
    return names
