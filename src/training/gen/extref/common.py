"""Shared paths and a small resumable, checksum-verifying downloader for workstream X."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# ── Paths ────────────────────────────────────────────────────────────────────
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
# Root of all external reference data; EXTREF_ROOT overrides it (used by the tests).
DATA_ROOT = os.environ.get("EXTREF_ROOT") or os.path.join(REPO, "data", "gen", "extref")
# A generic client name: no personal or project details are sent to the hosts.
USER_AGENT = "research-client"
CHUNK = 1 << 20


@dataclass
class Remote:
    """One remote file: where it is, where it goes and how to verify it."""

    url: str
    dest: str  # absolute path
    size: int | None = None
    md5: str | None = None
    sha256: str | None = None


def write_json_atomic(path: str, obj) -> None:
    """Write JSON via tmp + rename so an interrupted run never leaves a half file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def file_hash(path: str, algo: str) -> str:
    """Hex digest of a file, read in chunks (keeps memory flat for large archives)."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(r: Remote) -> bool:
    """True when the finished file matches the expected size and checksum."""
    if not os.path.isfile(r.dest):
        return False
    if r.size is not None and os.path.getsize(r.dest) != r.size:
        return False
    if r.md5 and file_hash(r.dest, "md5") != r.md5:
        return False
    if r.sha256 and file_hash(r.dest, "sha256") != r.sha256:
        return False
    return True


def fetch(r: Remote, retries: int = 40) -> str:
    """Download one file; resumes a `.part` file with an HTTP Range request.

    Returns "skip" (already present and verified), "ok" or "FAILED: <reason>".
    """
    if verify(r):
        return "skip"
    os.makedirs(os.path.dirname(r.dest), exist_ok=True)
    part = r.dest + ".part"
    err = ""
    for attempt in range(retries):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if r.size is None or have < r.size:
                req = urllib.request.Request(r.url, headers={"User-Agent": USER_AGENT})
                if have:
                    req.add_header("Range", f"bytes={have}-")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    # A server that ignores Range answers 200: start again from zero.
                    mode = "ab" if (have and resp.status == 206) else "wb"
                    with open(part, mode) as f:
                        while True:
                            b = resp.read(CHUNK)
                            if not b:
                                break
                            f.write(b)
            # A connection that closes early ends the stream without an error: keep the part and resume.
            if r.size is not None and os.path.getsize(part) < r.size:
                raise IOError("stream ended early")
            os.replace(part, r.dest)
            if verify(r):
                return "ok"
            err = "checksum or size mismatch"
            os.remove(r.dest)
        except Exception as e:  # network errors: wait and resume
            err = repr(e)
            time.sleep(min(30, 3 * (attempt + 1)))
    return f"FAILED: {err}"


def fetch_all(remotes: list[Remote], workers: int = 4) -> dict[str, str]:
    """Download many files with at most `workers` parallel connections; logs each result."""
    out: dict[str, str] = {}

    def one(r: Remote):
        res = fetch(r)
        print(f"{res:8s} {os.path.relpath(r.dest, DATA_ROOT)}", flush=True)
        return r.dest, res

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for dest, res in ex.map(one, remotes):
            out[dest] = res
    return out


def get_json(url: str):
    """GET a JSON API document."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))
