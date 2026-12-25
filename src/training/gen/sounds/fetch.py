"""Fetch + preprocess sound packs into data/gen/sounds/.

Usage (from the repo root, PY = data/.tools/venv/bin/python):
    $PY src/training/gen/sounds/fetch.py --list
    $PY src/training/gen/sounds/fetch.py --pack vcsl
    $PY src/training/gen/sounds/fetch.py --all [--workers 4]
    $PY src/training/gen/sounds/fetch.py --merge      # rebuild manifest.jsonl only
    $PY src/training/gen/sounds/fetch.py --pack X --redo   # drop X's results, process again

Every step is resumable: downloads continue from `.part` files, extracted
archives are marked `.done`, processed files are appended to
`packs/<pack>.partial.jsonl` and skipped on restart. `manifest.jsonl` is
rebuilt from all finished packs at the end of every run. Pure Python
(urllib, zipfile, tarfile, soundfile, scipy), so it runs on Linux too.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse  # noqa: E402
import shutil  # noqa: E402

from gen.sounds import paths  # noqa: E402
from gen.sounds.packs import PACKS, get_pack  # noqa: E402
from gen.sounds.packs.base import merge_manifest, run_pack  # noqa: E402


def _redo(name: str, root: str | None) -> None:
    """Delete the processed outputs (not the downloads) of one pack."""
    base = paths.pack_manifest(name, root)
    for p in (base, base.replace(".jsonl", ".partial.jsonl"), base.replace(".jsonl", ".rejected.jsonl")):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(paths.samples_dir(name, root), ignore_errors=True)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list packs and their state")
    ap.add_argument("--pack", action="append", default=[], help="pack name (repeatable)")
    ap.add_argument("--all", action="store_true", help="every pack")
    ap.add_argument("--merge", action="store_true", help="only rebuild manifest.jsonl")
    ap.add_argument("--redo", action="store_true", help="reprocess the given packs from the downloads")
    ap.add_argument("--clean-raw", action="store_true", help="delete downloads of finished packs afterwards")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="process only N items (test run, not finalised)")
    ap.add_argument("--root", default=None, help="data root (default data/gen/sounds)")
    args = ap.parse_args()

    if args.list:
        for name in PACKS:
            p = get_pack(name)
            state = "done" if os.path.exists(paths.pack_manifest(name, args.root)) else "todo"
            print(f"{name:18s} {state:5s} {p.licence:14s} ~{p.approx_size_mb:7.0f} MB  {p.title}")
        return
    names = list(PACKS) if args.all else args.pack
    for name in names:
        if args.redo:
            _redo(name, args.root)
        res = run_pack(get_pack(name), args.root, workers=args.workers, limit=args.limit)
        print(f"[fetch] {res}", flush=True)
        if args.clean_raw and os.path.exists(paths.pack_manifest(name, args.root)):
            shutil.rmtree(paths.raw_dir(name, args.root), ignore_errors=True)
    n = merge_manifest(args.root)
    print(f"[fetch] manifest.jsonl: {n} samples")


if __name__ == "__main__":
    main()
