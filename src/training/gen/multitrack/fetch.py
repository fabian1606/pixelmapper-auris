"""Downloads the openly licensed multitrack songs (resumable, CRC-checked). Licences: SOURCES.md.

Only sets whose licence does not forbid training are listed here. Zips are read by HTTP range requests
(analyze/fma_zip.py), so of MUSDB18-HQ only the 48 songs under a Creative Commons licence are fetched:
the 100 "DSD" songs come from the Cambridge-MT library, whose FAQ says no to AI training, and the two
Native Instruments songs are marked "Restricted".

Every file is verified (zip CRC32) and listed with its sha256 in raw/<source>/files.json.

Usage (repo root): $PY src/training/gen/multitrack/fetch.py [--sources musdb albumdb mshoxx jazzsamba archive]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import csv
import hashlib
import json
import subprocess
import threading
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gen.multitrack.common import OUT, RAW, USER_AGENT, analyze_on_path, write_json

analyze_on_path()
import fma_zip  # noqa: E402  (analyze/fma_zip.py, read-only)

ZENODO = "https://zenodo.org/records/{}/files/{}?download=1"
MAX_TOTAL_GB = 60  # agreed limit for everything under raw/
AUDIO = (".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff")

# ── What to take from each zip ───────────────────────────────────────────────


def musdb_wanted(name: str, _cache: dict = {}) -> bool:  # noqa: B006 (deliberate cache)
    """The four stems (the mixture is their sum) of the songs under a CC licence."""
    if not _cache:
        with open(RAW / "musdb_tracklist.csv", newline="") as fh:
            _cache.update({r["Track Name"]: r["License"] for r in csv.DictReader(fh)})
    parts = name.split("/")
    return len(parts) == 3 and parts[2] in ("drums.wav", "bass.wav", "other.wav", "vocals.wav") and _cache.get(parts[1], "").startswith("CC BY")


def jazz_wanted(name: str) -> bool:
    """Preferred takes of the asynchronous part (every instrument recorded alone, so no bleed)."""
    return "/preferred/" in name or "splits" in name


ZIPS = {
    "mshoxx": [(ZENODO.format(19599752, "mshoxxDB_v1.2.zip"), lambda n: True)],
    "musdb": [(ZENODO.format(3338373, "musdb18hq.zip"), musdb_wanted)],
    "albumdb": [(ZENODO.format(19683001, "masters_stereo.zip"), lambda n: True),
                (ZENODO.format(19683001, "stems_mixed.zip"), lambda n: True)],
    "jazzsamba": [(ZENODO.format(24626406, "JazzSAMBA-catalog.zip"), lambda n: True),
                  (ZENODO.format(24626406, "JazzSAMBA-async.zip"), jazz_wanted)],
}

# ── Download ─────────────────────────────────────────────────────────────────


def used_gb() -> float:
    """Downloaded so far (transferred bytes, not the unpacked size)."""
    total = 0
    for log in RAW.glob("*/files.json"):
        done = json.loads(log.read_text())
        if log.parent.name == "archive":
            total += sum(f["bytes"] for f in done.values())
        else:
            total += sum(e["compressed_size"] for i in log.parent.glob("*.index.json") for e in json.loads(i.read_text()) if e["name"] in done)
    return total / 1e9


def safe_path(root: Path, name: str) -> Path:
    """Target path of an archive entry; refuses names that would leave `root`."""
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"unsafe name in archive: {name}")
    return p


def fetch_zip(source: str, url: str, wanted) -> None:
    """Fetches the wanted entries of one remote zip into raw/<source>/."""
    root = RAW / source
    root.mkdir(parents=True, exist_ok=True)
    index = root / (url.split("/files/")[1].split("?")[0] + ".index.json")
    http = fma_zip.HttpSource(url, user_agent=USER_AGENT)
    if not index.exists():
        write_json(index, [vars(e) for e in fma_zip.read_central_directory(http)])
    entries = [fma_zip.ZipEntry(**e) for e in json.loads(index.read_text())]
    todo = [e for e in entries if e.file_size and not e.name.endswith("/") and wanted(e.name)]
    log_path = root / "files.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    print(f"[fetch] {source}: {len(todo)} files, {sum(e.compressed_size for e in todo) / 1e9:.1f} GB compressed", flush=True)
    for i, e in enumerate(todo):
        dest = safe_path(root, e.name)
        if e.name in log and dest.exists() and dest.stat().st_size == e.file_size:
            continue
        if used_gb() > MAX_TOTAL_GB:
            raise SystemExit(f"[fetch] stopped: more than {MAX_TOTAL_GB} GB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            log[e.name] = {"url": url, **fma_zip.extract_entry(http, e, str(dest), str(dest) + ".part")}
        except Exception as err:  # noqa: BLE001 - go on; the next run resumes the .part file
            print(f"[fetch] FAILED {e.name}: {err!r}", flush=True)
            continue
        write_json(log_path, log)
        if i % 20 == 0:
            print(f"[fetch] {source} {i + 1}/{len(todo)} {e.name}", flush=True)
    print(f"[fetch] done {source}: {len(log)} files", flush=True)


def unpack(archive: Path) -> None:
    """Unpacks zip / 7z / rar / tar.gz into "<archive>.d/". bsdtar refuses absolute paths and ".."."""
    out = archive.with_name(archive.name + ".d")
    out.mkdir(exist_ok=True)
    if zipfile.is_zipfile(archive):  # zipfile ignores stored permissions (some zips have unreadable folders) and unsafe paths
        subprocess.run(["/bin/chmod", "-R", "u+rwX", str(out)], check=False)
        with zipfile.ZipFile(archive) as z:
            z.extractall(out, [n for n in z.namelist() if n.lower().endswith((*AUDIO, ".txt", ".md")) and "__MACOSX" not in n])
        return
    subprocess.run(["/usr/bin/bsdtar", "-xf", str(archive), "-C", str(out)], check=True, capture_output=True)
    for p in out.rglob("*"):  # links could point outside, everything else than audio and text is not needed
        if p.is_symlink() or (p.is_file() and p.suffix.lower() not in (*AUDIO, ".txt", ".pdf", ".md")):
            p.unlink()


def fetch_one(item: str, f: dict, log: dict, lock: threading.Lock) -> None:
    """One archive.org file: resumable download, md5 against the item's metadata, unpacked when it is an archive."""
    key = f"{item}/{f['name']}"
    dest = safe_path(RAW / "archive", key)
    if key in log and dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://archive.org/download/{item}/{urllib.parse.quote(f['name'])}"
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and dest.stat().st_size == f["size"] > 0:  # downloaded before, but unpacking had failed
        os.replace(dest, part)
        r = subprocess.CompletedProcess([], 0)
    else:
        r = subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-A", USER_AGENT, "-o", str(part), url], check=False)
    if r.returncode or not part.exists():
        print(f"[fetch] FAILED {key} (curl {r.returncode})", flush=True)
        return
    with open(part, "rb") as fh:
        md5 = hashlib.file_digest(fh, "md5").hexdigest()
    if f.get("md5") and md5 != f["md5"]:
        print(f"[fetch] BAD CHECKSUM {key}", flush=True)
        part.unlink()
        return
    size = part.stat().st_size
    os.replace(part, dest)
    if f.get("unpack"):
        try:
            unpack(dest)
        except (subprocess.CalledProcessError, OSError) as err:
            print(f"[fetch] cannot unpack {key}: {err!r}", flush=True)
            return
        dest.write_bytes(b"")  # an empty file marks "done"; the content is unpacked, size and md5 are in the log
    with lock:
        log[key] = {"url": url, "md5": md5, "bytes": size}
        write_json(RAW / "archive" / "files.json", log)


def fetch_archive() -> None:
    """archive.org items chosen in archive_items.json (archive_pick.py), smallest first, three files at a time."""
    chosen = json.loads((Path(__file__).parent / "archive_items.json").read_text())
    log_path = RAW / "archive" / "files.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    lock = threading.Lock()

    def job(it_f: tuple[str, dict]) -> None:
        """One file, unless the limit is reached."""
        item, f = it_f
        if f"{item}/{f['name']}" in log:
            return
        with lock:
            full = used_gb() + f["size"] / 1e9 > MAX_TOTAL_GB
        if full:
            print(f"[fetch] skipped {item}/{f['name']}: more than {MAX_TOTAL_GB} GB in total", flush=True)
            return
        fetch_one(item, f, log, lock)
        if f["size"] > 5e7:
            print(f"[fetch] archive {item}/{f['name']} ({f['size'] / 1e6:.0f} MB) done, {used_gb():.1f} GB in total", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(job, [(item, f) for item, spec in chosen.items() for f in spec["files"]]))
    print("[fetch] archive done", flush=True)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="*", default=[*ZIPS, "archive"])
    args = ap.parse_args()
    for s in args.sources:
        if s == "archive":
            fetch_archive()
        else:
            for url, wanted in ZIPS[s]:
                fetch_zip(s, url, wanted)
    print(f"[fetch] total {used_gb():.1f} GB in {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
