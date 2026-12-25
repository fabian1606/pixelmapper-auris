"""SSME (TU Delft, OSF eydxk): unpack the split archive, write manifest + normalised annotations.

Outputs under data/gen/extref/ssme/:
  audio/<id>.mp3            the tracks (id = SoundCloud track id, as named in the archive)
  mat/<id>.mat              original annotation files
  annotations/<id>.json     normalised events (see `normalise`)
  manifest.json             one row per track (id, duration, licence, source URL, checksums)

Usage (repo root): $PY src/training/gen/extref/ssme_build.py
Resumable: members already unpacked with the right size are skipped; members whose archive
parts are not downloaded yet are reported as pending.
"""
import io
import json
import os
import sys

import scipy.io
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, write_json_atomic  # noqa: E402
from gen.extref.split_zip import SplitZip  # noqa: E402

ROOT = os.path.join(DATA_ROOT, "ssme")
LAST_PART = os.path.join(ROOT, "raw", "mp3s_soundcloud_cc_event_detection.zip")
DATE_CHECKED = "2026-12-20"
# What the live pages say (checked on DATE_CHECKED, see README.md of this folder).
LICENCE_NOTE = ("OSF project page states no licence (node_license empty). Project wiki / readme: all tracks "
                "are Creative Commons tracks from SoundCloud; the CC variant per track is not recorded in the "
                "dataset. Used for internal measurement only; not redistributed, not trained on.")


def _vec(mat: dict, key: str) -> list[float]:
    """A MATLAB vector as a flat list of floats (missing or empty -> [])."""
    if key not in mat:
        return []
    return [float(v) for v in mat[key].reshape(-1).tolist()]


def normalise(mat: dict, track_id: str) -> dict:
    """Events of one track in our common form.

    The dataset distinguishes: drop (a point), build and break (start / end pairs), all set by
    experts at whole seconds, plus the times of listener comments that mention each event
    (`*_tc`, temporally noisy by design). It does not say who annotated or how many agreed:
    `annotator` is the generic "expert" and `agreement` stays null.
    """
    events, problems, placeholders = [], [], 0
    # A time of 0 (for spans: start AND end 0) is the dataset's placeholder for "none": with these
    # removed the totals are exactly the readme's 435 drops, 596 builds and 372 breaks.
    for t in _vec(mat, "drop"):
        if t == 0:
            placeholders += 1
            continue
        events.append({"type": "drop", "time": t, "end": None, "annotator": "expert", "agreement": None})
    for kind in ("build", "break"):
        starts, ends = _vec(mat, f"{kind}_start"), _vec(mat, f"{kind}_end")
        if len(starts) != len(ends):
            problems.append(f"{kind}: {len(starts)} starts but {len(ends)} ends (unpaired times kept as points)")
        for i in range(max(len(starts), len(ends))):
            if i < len(starts) and i < len(ends):
                if starts[i] == 0 and ends[i] == 0:
                    placeholders += 1
                    continue
                event = {"type": kind, "time": starts[i], "end": ends[i], "annotator": "expert", "agreement": None}
                if ends[i] < starts[i]:
                    # Kept as stored, but flagged: the loader leaves such spans out by default.
                    problems.append(f"{kind} {i}: end {ends[i]} before start {starts[i]}")
                    event["invalid"] = True
                events.append(event)
            elif i < len(starts):
                events.append({"type": f"{kind}_start", "time": starts[i], "end": None, "annotator": "expert",
                               "agreement": None})
            else:
                events.append({"type": f"{kind}_end", "time": ends[i], "end": None, "annotator": "expert",
                               "agreement": None})
    for kind in ("drop", "build", "break"):
        for t in _vec(mat, f"{kind}_tc"):
            events.append({"type": f"{kind}_comment", "time": t, "end": None, "annotator": "listener comment",
                           "agreement": None})
    events.sort(key=lambda e: (e["time"], e["type"]))
    return {"track_id": track_id, "time_unit": "seconds from the start of the mp3", "time_resolution_s": 1.0,
            "events": events, "problems": problems, "placeholders_removed": placeholders,
            "has_expert_labels": any(e["annotator"] == "expert" for e in events)}


def main() -> int:
    archive = SplitZip(LAST_PART)
    for sub in ("audio", "mat", "annotations"):
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    meta_path = os.path.join(ROOT, "soundcloud_meta.json")
    sc_meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    by_id: dict[str, dict] = {}
    pending = 0
    for m in archive.members:
        base = os.path.basename(m.name)
        track_id, ext = os.path.splitext(base)
        if ext not in (".mp3", ".mat"):
            continue
        row = by_id.setdefault(track_id, {"id": track_id})
        dest = os.path.join(ROOT, "audio" if ext == ".mp3" else "mat", base)
        if not (os.path.exists(dest) and os.path.getsize(dest) == m.size):
            if not archive.available(m):
                pending += 1
                continue
            data = archive.read(m)  # CRC-32 verified
            with open(dest + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dest + ".tmp", dest)
        if ext == ".mp3":
            info = sf.info(dest)
            row.update({"audio": f"audio/{base}", "bytes": m.size, "crc32": f"{m.crc32:08x}",
                        "duration_s": round(info.duration, 3), "samplerate": info.samplerate,
                        "channels": info.channels})
        else:
            with open(dest, "rb") as f:
                ann = normalise(scipy.io.loadmat(io.BytesIO(f.read())), track_id)
            write_json_atomic(os.path.join(ROOT, "annotations", track_id + ".json"), ann)
            row["annotation"] = f"annotations/{track_id}.json"
            row["n_events"] = {t: sum(1 for e in ann["events"] if e["type"] == t)
                               for t in sorted({e["type"] for e in ann["events"]})}
            row["annotation_problems"] = ann["problems"]
            row["has_expert_labels"] = ann["has_expert_labels"]
    tracks = []
    for track_id, row in sorted(by_id.items()):
        if "audio" not in row or "annotation" not in row:
            continue
        sc = sc_meta.get(track_id, {})
        row.update({
            "genre": "EDM (dataset scope; no genre per track given)",
            "title": sc.get("title"), "artist": sc.get("author_name"),
            # The archive names files by SoundCloud track id; this is the canonical address of that id.
            "source_url": sc.get("permalink") or f"https://api.soundcloud.com/tracks/{track_id}",
            "source_online": sc.get("online"),
            "licence": sc.get("licence") or "Creative Commons, variant not recorded (see licence_note)",
            "licence_url": sc.get("licence_url"),
            "licence_evidence": sc.get("licence_evidence") or "dataset readme / project description only",
        })
        tracks.append(row)
    write_json_atomic(os.path.join(ROOT, "manifest.json"), {
        "source": "Socially Significant Music Events (Yadati, Larson, Liem, Hanjalic; TU Delft)",
        "source_url": "https://osf.io/eydxk/", "date_checked": DATE_CHECKED, "licence_note": LICENCE_NOTE,
        "archive_parts": archive.n_parts, "tracks": tracks})
    print(f"tracks complete: {len(tracks)} of {len(by_id)}; archive members still pending: {pending}")
    return 0 if pending == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
