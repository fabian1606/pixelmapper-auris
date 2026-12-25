"""Finds full-length stem sets of songs on archive.org (metadata only, no audio) -> raw/archive/candidates.json.

archive.org has many remix kits released by the artists under Creative Commons licences, but also uploads of
commercial multitracks with a made-up licence. So this script only PROPOSES songs (item, files of equal length);
which artists count as rights holders is decided by hand in archive_pick.py.

A song = at least `MIN_STEMS` audio files in one folder (or with one title prefix) that have the same length
(within 1.5 %, at least 75 s). Zips are listed remotely by range request (analyze/fma_zip.py); in a zip the
length of a WAV is estimated from its size only, so equal sizes stand for equal lengths there.

Usage (repo root): $PY src/training/gen/multitrack/archive_scan.py [--ids file]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import collections
import json
import re
import subprocess
import time
import urllib.parse

from gen.multitrack.common import RAW, USER_AGENT, analyze_on_path, write_json

analyze_on_path()
import fma_zip  # noqa: E402

META = RAW / "archive" / "_meta"
AUDIO = re.compile(r"\.(wav|flac|mp3|aiff?|ogg)$", re.I)
QUERIES = (
    "title:(stems) AND mediatype:audio AND licenseurl:*",
    "(title:(multitrack OR multitracks) OR subject:(stems OR multitrack OR multitracks)) AND mediatype:audio AND licenseurl:*",
    '(title:(remix AND (kit OR pack OR stems OR parts)) OR title:("multi-tracks" OR "multi-track") OR description:("stems for" OR "all the stems" OR "remix stems")) AND mediatype:audio AND licenseurl:*',
)
MIN_STEMS = 4
MIN_S = 75.0


def curl(url: str, *args: str) -> str:
    """GET as text (curl uses the system's certificates)."""
    return subprocess.run(["curl", "-sSL", "-m", "90", "-A", USER_AGENT, *args, url], capture_output=True, text=True, check=False).stdout


def search() -> list[str]:
    """Item ids with a free licence that allows derived works (no ND)."""
    out: dict[str, None] = {}
    for q in QUERIES:
        d = json.loads(curl("https://archive.org/advancedsearch.php", "-G", "--data-urlencode", f"q={q}", "-d", "rows=900", "-d", "output=json",
                            *sum((["-d", f"fl[]={f}"] for f in ("identifier", "licenseurl", "item_size")), [])))
        for x in d["response"]["docs"]:
            if re.search(r"licenses/by(-nc)?(-sa)?/", str(x.get("licenseurl"))) and x.get("item_size", 0) > 2e7:
                out[x["identifier"]] = None
    return list(out)


def seconds(v: object) -> float:
    """archive.org length field ("253.4" or "4:13") in seconds."""
    try:
        s = 0.0
        for p in str(v).split(":"):
            s = s * 60 + float(p)
        return s
    except ValueError:
        return 0.0


def same_length_groups(files: list[dict], key: str, tol: float) -> list[list[dict]]:
    """Files grouped by folder / title prefix, then the biggest set with (nearly) the same `key`."""
    by_dir = collections.defaultdict(list)
    for f in files:
        by_dir[os.path.dirname(f["name"])].append(f)
    out = []
    for fs in by_dir.values():
        # Items with several songs in one folder name their files "<song> - <stem>": split by length first.
        rest = sorted(fs, key=lambda f: f[key])
        while rest:
            ref = collections.Counter(round(f[key] / (tol * 20 if tol > 1 else 1), 0) for f in rest).most_common(1)[0][0] * (tol * 20 if tol > 1 else 1)
            grp = [f for f in rest if abs(f[key] - ref) <= max(tol * ref if tol < 1 else tol, 1)]
            if len(grp) < MIN_STEMS:
                break
            out.append(grp)
            rest = [f for f in rest if f not in grp]
    return out


def scan(item: str) -> dict:
    """Metadata of one item + its possible songs."""
    p = META / f"{item}.json"
    if not p.exists():
        txt = curl(f"https://archive.org/metadata/{item}")
        json.loads(txt)
        p.write_text(txt)
        time.sleep(0.5)
    d = json.loads(p.read_text())
    m, files = d.get("metadata", {}), d.get("files", [])
    # mp3 derivative of each original: enough for levels and rhythm, a tenth of the size
    deriv = {f["original"]: f["name"] for f in files if isinstance(f.get("original"), str) and f.get("source") == "derivative" and "MP3" in f.get("format", "")}
    loose = [{"name": f["name"], "size": int(f.get("size", 0)), "md5": f.get("md5"), "len": seconds(f.get("length", 0)), "mp3": deriv.get(f["name"])}
             for f in files if f.get("source") == "original" and AUDIO.search(f["name"])]
    songs = [{"kind": "loose", "len": g[0]["len"], "files": g} for g in same_length_groups([f for f in loose if f["len"] >= MIN_S], "len", 0.015)]
    zips = [f for f in files if f.get("source") == "original" and f["name"].lower().endswith(".zip")]
    for z in zips:
        url = f"https://archive.org/download/{item}/{urllib.parse.quote(z['name'])}"
        idx = META / f"{item}__{re.sub(r'[^A-Za-z0-9]+', '_', z['name'])[:80]}.zipidx.json"
        try:
            if not idx.exists():
                write_json(idx, [vars(e) for e in fma_zip.read_central_directory(fma_zip.HttpSource(url, retries=2, user_agent=USER_AGENT))])
        except Exception as err:  # noqa: BLE001 - some items are restricted or broken
            print(f"[scan] {item} {z['name']}: {err!r}"[:160], flush=True)
            continue
        es = [{"name": e["name"], "size": e["file_size"], "len": 0} for e in json.loads(idx.read_text())
              if AUDIO.search(e["name"]) and "__MACOSX" not in e["name"] and e["file_size"] > 3e5]
        songs.append({"kind": "zip", "zip": z["name"], "zip_size": int(z["size"]), "files": es})
    other = [f["name"] for f in files if f.get("source") == "original" and f["name"].lower().endswith((".7z", ".rar", ".tar.gz"))]
    return {"item": item, "title": m.get("title"), "creator": m.get("creator"), "licence": m.get("licenseurl"), "subject": m.get("subject"),
            "description": re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", str(m.get("description", ""))))[:300], "songs": songs, "other": other}


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", help="text file with item ids instead of the search")
    args = ap.parse_args()
    META.mkdir(parents=True, exist_ok=True)
    ids = open(args.ids).read().split() if args.ids else search()
    print(f"[scan] {len(ids)} items", flush=True)
    out = {}
    for i, item in enumerate(ids):
        try:
            r = scan(item)
        except Exception as err:  # noqa: BLE001 - go on, a rerun retries
            print(f"[scan] FAILED {item}: {err!r}"[:160], flush=True)
            continue
        if r["songs"] or r["other"]:
            out[item] = r
        if i % 25 == 0:
            print(f"[scan] {i + 1}/{len(ids)}", flush=True)
            write_json(RAW / "archive" / "candidates.json", out)
    write_json(RAW / "archive" / "candidates.json", out)
    print(f"[scan] done: {len(out)} items with songs", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
