"""Resumable, checksum-verified downloads and safe archive extraction.

Pure Python (urllib + hashlib + zipfile/tarfile) so the fetch runs the same on
macOS and Linux. Downloads go to `<dest>.part` and are resumed with an HTTP
Range request; the finished file is checksum-verified (when a checksum is
known) and renamed atomically. Extraction refuses absolute paths, `..` and
links, and marks a finished extraction with a `.done` file.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

# Generic client name (no personal details in requests).
USER_AGENT = "gen-sounds-fetch/1.0 (research dataset builder)"
CHUNK = 1 << 20


# ── Hashing ─────────────────────────────────────────────────────────────────


def file_hash(path: str, algo: str = "sha256") -> str:
    """Hex digest of a file (streamed)."""
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: str) -> str:
    """Git blob id of a file (sha1 of "blob <size>\\0" + content)."""
    h = hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _check(path: str, checksum: str | None) -> bool:
    """True when `checksum` ("md5:..." / "sha256:..." / "gitsha1:..." / None) matches."""
    if not checksum:
        return True
    algo, _, want = checksum.partition(":")
    got = git_blob_sha1(path) if algo == "gitsha1" else file_hash(path, algo)
    return got.lower() == want.lower()


# ── Download ────────────────────────────────────────────────────────────────


def download(url: str, dest: str, checksum: str | None = None, retries: int = 5, quiet: bool = False) -> str:
    """Download `url` to `dest` (resumable, atomic, verified). Returns `dest`.

    Skips the download when `dest` exists and matches the checksum. A
    checksum mismatch of a finished download deletes it and raises.
    """
    if os.path.exists(dest):
        if _check(dest, checksum):
            return dest
        print(f"[fetch] checksum mismatch for existing {dest}, re-downloading")
        os.remove(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for attempt in range(retries):
        try:
            _download_part(url, part, quiet)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            # Keep the partial file: the next attempt resumes from its size.
            wait = min(60, 5 * (attempt + 1))
            print(f"[fetch] {url}: {exc!r}, retry in {wait}s ({attempt + 1}/{retries})")
            time.sleep(wait)
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {url}")
    if not _check(part, checksum):
        os.remove(part)
        raise RuntimeError(f"checksum mismatch: {url} (expected {checksum})")
    os.replace(part, dest)
    return dest


def _download_part(url: str, part: str, quiet: bool) -> None:
    """Fetch (the rest of) `url` into `part`, resuming via a Range request."""
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if have:
        req.add_header("Range", f"bytes={have}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # range not satisfiable: file already complete
            return
        raise
    with resp:
        # A 200 answer to a Range request means the server ignored it: restart.
        mode = "ab" if have and resp.status == 206 else "wb"
        total = resp.headers.get("Content-Length")
        total = int(total) + (have if mode == "ab" else 0) if total else None
        done = have if mode == "ab" else 0
        last = time.time()
        with open(part, mode) as fh:
            for block in iter(lambda: resp.read(CHUNK), b""):
                fh.write(block)
                done += len(block)
                if not quiet and time.time() - last > 10:
                    pct = f"{100 * done / total:.1f}%" if total else "?"
                    print(f"[fetch] {os.path.basename(part)}: {done / 1e6:.1f} MB ({pct})", flush=True)
                    last = time.time()
        if total is not None and done < total:
            raise ConnectionError(f"short read {done}/{total}")


# ── Extraction ──────────────────────────────────────────────────────────────


def _safe_target(root: str, name: str) -> str | None:
    """Join `name` under `root`, or None for absolute / escaping paths."""
    name = name.replace("\\", "/")
    if name.startswith("/") or any(p == ".." for p in name.split("/")):
        return None
    target = os.path.abspath(os.path.join(root, name))
    return target if target.startswith(os.path.abspath(root) + os.sep) else None


def extract(archive: str, out_dir: str, members: callable | None = None) -> str:
    """Extract a zip / tar(.gz/.bz2/.xz) / 7z archive into `out_dir` (idempotent).

    `members(name) -> bool` optionally filters which entries to extract.
    Links and unsafe paths are skipped. Returns `out_dir`.
    """
    marker = out_dir.rstrip("/") + ".done"
    if os.path.exists(marker):
        return out_dir
    tmp = out_dir.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if archive.endswith(".7z"):
        import py7zr  # optional dependency, only for .7z packs (pure Python wheels)

        with py7zr.SevenZipFile(archive) as zf:
            names = [n for n in zf.getnames() if _safe_target(tmp, n) and (members is None or members(n))]
            zf.extract(path=tmp, targets=names)
        for dp, dn, fn in os.walk(tmp):  # drop links an archive might contain
            for f in fn + dn:
                if os.path.islink(os.path.join(dp, f)):
                    os.remove(os.path.join(dp, f))
    elif zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                target = _safe_target(tmp, info.filename)
                if target is None or info.is_dir() or (members and not members(info.filename)):
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    else:
        with tarfile.open(archive) as tf:
            for info in tf:
                target = _safe_target(tmp, info.name)
                if target is None or not info.isfile() or (members and not members(info.name)):
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                src = tf.extractfile(info)
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    with open(marker, "w") as fh:
        fh.write("ok\n")
    return out_dir
