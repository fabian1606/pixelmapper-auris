"""Download the MusiLux dataset (Hugging Face JoeyyyD/MusiLux) at a pinned revision.

Usage (repo root): $PY src/training/gen/extref/fetch_musilux.py [--small]
--small fetches only README, metadata, timecodes and stage files (a few MB).
Large files are verified by their LFS sha256, small ones by size. Resumable.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, Remote, fetch_all, get_json, write_json_atomic  # noqa: E402

REPO_ID = "JoeyyyD/MusiLux"
API = f"https://huggingface.co/api/datasets/{REPO_ID}?blobs=true"
RAW = os.path.join(DATA_ROOT, "musilux", "raw")
SMALL_PREFIXES = ("README.md", "metadata/", "timecode/", "original_timecode/", "stages/", "stage_profiles/")


def main() -> int:
    small = "--small" in sys.argv
    info = get_json(API)
    sha = info["sha"]  # pin the revision so every file comes from the same commit
    remotes, record = [], []
    for s in info["siblings"]:
        name = s["rfilename"]
        if name == ".gitattributes" or (small and not name.startswith(SMALL_PREFIXES)):
            continue
        lfs = (s.get("lfs") or {}).get("sha256")
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{sha}/{name}"
        remotes.append(Remote(url, os.path.join(RAW, name), s.get("size"), sha256=lfs))
        record.append({"name": name, "size": s.get("size"), "sha256": lfs, "url": url})
    if not small:
        write_json_atomic(os.path.join(DATA_ROOT, "musilux", "source_files.json"),
                          {"repo": f"https://huggingface.co/datasets/{REPO_ID}", "revision": sha,
                           "last_modified": info.get("lastModified"), "card_license": info["cardData"].get("license"),
                           "files": record})
    res = fetch_all(remotes, workers=4)
    bad = [k for k, v in res.items() if v.startswith("FAILED")]
    print(f"done: {len(res) - len(bad)} ok, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
