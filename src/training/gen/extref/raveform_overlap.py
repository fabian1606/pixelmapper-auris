"""Count Raveform tracks whose artist + title match FMA audio we already hold.

Reads only the Raveform track list (tracks.jsonl + names of the structure files, fetched
from inside the remote zip by Range requests; no audio, nothing from YouTube).
Usage (repo root): $PY src/training/gen/extref/raveform_overlap.py
"""
import csv
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, REPO, write_json_atomic  # noqa: E402
from gen.extref.remote_zip import open_remote_zip  # noqa: E402

ZIP_URL = "https://huggingface.co/datasets/taejunkim/raveform/resolve/main/raveform.zip"
OUT = os.path.join(DATA_ROOT, "raveform")
FMA_GEN = os.path.join(REPO, "data", "gen", "real", "fma", "manifest.csv")
FMA_ANALYZE = os.path.join(REPO, "data", "analyze", "fma", "manifest.json")


def norm(s: str) -> str:
    """Lower-case, strip accents, brackets ("[Label]", "(Original Mix)") and punctuation."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = re.sub(r"\[[^\]]*\]|\((original mix|original)\)", " ", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def fetch_lists() -> None:
    """Fetch the two small listings from the remote zip once."""
    if os.path.exists(os.path.join(OUT, "tracks.jsonl")) and os.path.exists(os.path.join(OUT, "structure_files.json")):
        return
    os.makedirs(OUT, exist_ok=True)
    z = open_remote_zip(ZIP_URL)
    with open(os.path.join(OUT, "tracks.jsonl"), "wb") as f:
        f.write(z.read("raveform/tracks.jsonl"))
    names = sorted(os.path.basename(i.filename) for i in z.infolist()
                   if i.filename.startswith("raveform/structures/") and not i.filename.endswith("/"))
    write_json_atomic(os.path.join(OUT, "structure_files.json"), names)


def fma_tracks() -> list[dict]:
    """Artist + title of every FMA track held locally (both FMA folders)."""
    out = []
    with open(FMA_GEN, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({"set": "gen/real/fma", "id": r["track_id"], "artist": r["artist"], "title": r["title"]})
    with open(FMA_ANALYZE, encoding="utf-8") as f:
        man = json.load(f)
    for v in man.values():
        if isinstance(v, list):
            for r in v:
                if isinstance(r, dict) and "artist" in r:
                    out.append({"set": "analyze/fma", "id": str(r.get("track_id", r.get("id"))),
                                "artist": r["artist"], "title": r.get("title", "")})
    return out


def main() -> None:
    fetch_lists()
    with open(os.path.join(OUT, "structure_files.json"), encoding="utf-8") as f:
        annotated = {n.split(".")[1] for n in json.load(f) if n.count(".") >= 2}
    rave = []
    with open(os.path.join(OUT, "tracks.jsonl"), encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            artist, _, title = t["title"].partition(" - ")
            rave.append({"id": t["id"], "raw": t["title"], "artist": norm(artist), "title": norm(title),
                         "annotated": t["id"] in annotated})
    fma = fma_tracks()
    by_pair = {}
    for r in rave:
        by_pair.setdefault((r["artist"], r["title"]), []).append(r)
    rave_artists = {r["artist"] for r in rave if r["annotated"]}
    exact, artist_only = [], set()
    for t in fma:
        a, ti = norm(t["artist"]), norm(t["title"])
        if a and a in rave_artists:
            artist_only.add(a)
        for r in by_pair.get((a, ti), []):
            if a and ti:
                exact.append({"fma": t, "raveform_id": r["id"], "raveform_title": r["raw"], "annotated": r["annotated"]})
    res = {"raveform_tracks": len(rave), "raveform_annotated": sum(r["annotated"] for r in rave),
           "fma_tracks_held": len(fma), "exact_artist_title_matches": len(exact),
           "of_which_annotated": sum(m["annotated"] for m in exact),
           "fma_artists_also_among_annotated_raveform_artists": sorted(artist_only), "matches": exact}
    write_json_atomic(os.path.join(OUT, "fma_overlap.json"), res)
    print({k: v for k, v in res.items() if k != "matches"})
    for m in exact:
        print(m)


if __name__ == "__main__":
    main()
