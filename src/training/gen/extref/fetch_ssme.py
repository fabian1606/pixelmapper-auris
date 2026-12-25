"""Download the SSME archive parts (TU Delft, OSF node eydxk) with md5 verification.

Usage (repo root): $PY src/training/gen/extref/fetch_ssme.py
Resumable: verified files are skipped, partial files continue with a Range request.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, Remote, fetch_all, get_json, write_json_atomic  # noqa: E402

OSF_NODE = "eydxk"
API = f"https://api.osf.io/v2/nodes/{OSF_NODE}/files/osfstorage/?page%5Bsize%5D=100"
RAW = os.path.join(DATA_ROOT, "ssme", "raw")


def main() -> int:
    listing = get_json(API)
    remotes, record = [], []
    for f in listing["data"]:
        a = f["attributes"]
        if a["kind"] != "file":
            continue
        md5 = a["extra"]["hashes"]["md5"]
        remotes.append(Remote(f["links"]["download"], os.path.join(RAW, a["name"]), a["size"], md5=md5))
        record.append({"name": a["name"], "size": a["size"], "md5": md5, "sha256": a["extra"]["hashes"]["sha256"],
                       "url": f["links"]["download"], "date_modified": a["date_modified"]})
    # The file list as served by OSF on the day of the download (provenance).
    write_json_atomic(os.path.join(DATA_ROOT, "ssme", "source_files.json"),
                      {"osf_node": f"https://osf.io/{OSF_NODE}/", "files": sorted(record, key=lambda r: r["name"])})
    res = fetch_all(remotes, workers=4)
    bad = [k for k, v in res.items() if v.startswith("FAILED")]
    print(f"done: {len(res) - len(bad)} ok, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
