"""Harmonix Set annotations -> song-form skeleton library (real forms for pop / hip-hop / band).

Run from the repo root (about 2 s, rerunnable, atomic writes):
    $PY -I src/training/gen/compose/form_extract.py [--show N]

Input (read-only, see data/gen/forms/SOURCE.md):
    data/train/harmonix/annotations/{segments,beats_and_downbeats}/<id>.txt, metadata.csv
    data/train/cache/splits.json   the split the transfer probe evaluates with
Output: data/gen/forms/
    skeletons.json   {"schema", "split_file", "split_sha256", "skeletons": [...]}
    heldout.json     ids of the val + test split (never allowed in skeletons.json; checked by the
                     loader and by test_skeleton.py, also on machines without the Harmonix cache)
    stats.json       counts: eligible / dropped songs per reason, sections per function, bar lengths

SPLIT SAFETY: the transfer test (gen/probe) evaluates on the Harmonix **test** split. Only ids of the
`train` list of splits.json become skeletons; val and test never do. The split is read from the same
file the probe and the training code read (`gen.probe.common.HARMONIX_CACHE / "splits.json"`); when it
is missing this script stops instead of guessing.

One skeleton (all lengths in bars of the song's own meter, counted from the annotated downbeats):
    {"id": "0001_12step",            # Harmonix track id
     "genre_hx": "R&B",              # Harmonix metadata genre
     "bucket": "pop",                # generator genre it serves: pop | hiphop | band | dance | none
     "ts": [4, 4],                   # meter of the generator: [4,4] | [3,4] | [6,8]
     "bpm": 113.0,                   # counted-beat tempo from the median annotated beat interval
                                     # (6/8: dotted quarter = annotated 8th-note rate / 3)
     "bars": 73, "duration_s": 138.1,   # music span covered by the sections (leading silence excluded)
     "irregular_bars": 0,            # bars whose annotated beat count differs from the meter
     "sections": [{"fn": "intro", "raw": "intro", "bars": 4, "flags": []}, ...]}
`fn` (function) is the normalised Harmonix label: intro verse prechorus chorus postchorus bridge solo
inst break build outro other. The mapping fn -> generator section kind lives in `skeleton.py`.

Rules (numbers of affected songs / sections are written to stats.json):
  * Boundaries are snapped to the nearest annotated downbeat (83 % of all boundaries are within 0.1
    beat of one; the rest are pickups / mid-bar annotations). Section length = number of downbeats
    between its snapped boundaries, so nothing is derived from seconds or a tempo guess.
  * Bars with an odd beat count (a 2/4 bar in a 4/4 song ...) count as one bar ("regularised"). Songs
    where more than 10 % of the bars are irregular change meter and are dropped, as are songs whose
    main bar has not 3, 4 or 6 annotated beats.
  * `silence` (always the leading section in the train split) and the `end` marker are no sections.
  * Sections that snap to 0 bars vanish (their time belongs to the neighbours). `transition` sections
    of up to 4 bars and any section of 1 bar are merged into the previous section (the next one at the
    start): they are tails / pickups, not sections with their own arrangement. This creates real
    odd lengths (9, 10, 17 bars ...), which the composer keeps.
  * Trailing digits / letters are stripped (verse2, chorus3, transition2a); unknown labels become
    `other`. Songs with more than 25 % of their bars in `other` are dropped (no usable form).
  * Skeletons outside 1.5-5 min or with fewer than 4 sections are kept in the file but get
    `"usable": false` with a reason; the composer only draws usable ones.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import collections
import csv
import hashlib
import json
import re

import numpy as np

from gen.probe.common import HARMONIX_CACHE, REPO  # the split file the probe evaluates with

ANNOTATIONS = REPO / "data" / "train" / "harmonix" / "annotations"
OUT_DIR = REPO / "data" / "gen" / "forms"
SCHEMA = "pmgen-forms/1"

# ── Label normalisation ──────────────────────────────────────────────────────
# Harmonix base label (digits stripped) -> (function, flags).
LABELS = {
    "intro": ("intro", ()), "opening": ("intro", ()), "fadein": ("intro", ()), "instintro": ("intro", ()),
    "rhythmlessintro": ("intro", ("quiet",)), "intropt": ("intro", ()),
    "verse": ("verse", ()), "raps": ("verse", ()), "slowverse": ("verse", ("quiet",)), "verse_slow": ("verse", ("quiet",)),
    "preverse": ("verse", ()), "postverse": ("verse", ()),
    "verseinst": ("verse", ("inst",)), "instrumentalverse": ("verse", ("inst",)),
    "prechorus": ("prechorus", ()),
    "chorus": ("chorus", ()), "altchorus": ("chorus", ()), "refrain": ("chorus", ()),
    "quietchorus": ("chorus", ("quiet",)),
    "instchorus": ("chorus", ("inst",)), "intchorus": ("chorus", ("inst",)), "chorusinst": ("chorus", ("inst",)),
    "chorus_instrumental": ("chorus", ("inst",)),
    "postchorus": ("postchorus", ()),
    "bridge": ("bridge", ()), "instbridge": ("bridge", ("inst",)),
    "solo": ("solo", ()), "guitarsolo": ("solo", ()), "gtr": ("solo", ()), "guitar": ("solo", ()), "synth": ("solo", ()),
    "saxobeat": ("solo", ()),
    "inst": ("inst", ()), "instrumental": ("inst", ()), "mainriff": ("inst", ()), "oddriff": ("inst", ()),
    "break": ("break", ()), "breakdown": ("break", ()), "quiet": ("break", ()), "slow": ("break", ()),
    "gtrbreak": ("break", ()), "stutter": ("break", ()),
    "build": ("build", ()), "drumroll": ("build", ()),
    "transition": ("transition", ()),
    "outro": ("outro", ()), "bigoutro": ("outro", ()), "vocaloutro": ("outro", ()), "outroa": ("outro", ()),
    "bre": ("outro", ()),  # "big rock ending" (Rock Band term)
    "silence": ("silence", ()), "end": ("end", ()),
}

# Harmonix metadata genre -> generator genre the skeleton serves ("dance": kept apart, see README;
# "none": not used).
BUCKETS = {
    "Pop": "pop", "R&B": "pop", "Reggaeton": "pop",
    "Hip-Hop": "hiphop",
    "Rock": "band", "Alternative": "band", "Metal": "band", "Classic Rock": "band", "Grunge": "band", "Prog": "band",
    "Blues": "band", "Indie Rock": "band", "Punk": "band", "Country": "band", "Funk/Disco": "band",
    "Dance/Electronic": "dance",
}

MAX_IRREGULAR = 0.10  # share of bars with an odd beat count above which a song is dropped
MAX_OTHER = 0.25  # share of bars with unknown labels above which a song is dropped
MIN_S, MAX_S = 90.0, 300.0  # usable music span (generator tracks are 1.5-5 min)
MIN_SECTIONS = 4


def normalise(label: str) -> tuple[str, tuple[str, ...]]:
    """(function, flags) of a raw Harmonix segment label."""
    lab = label.strip().lower()
    if lab not in LABELS:
        lab = re.sub(r"\d+[a-z]?$", "", lab)  # verse2, transition2a, intropt2 -> base label
    return LABELS.get(lab, ("other", ()))


# ── Reading ──────────────────────────────────────────────────────────────────


def read_beats(track: str) -> tuple[np.ndarray, np.ndarray]:
    """(beat times, beat number in bar) of a track."""
    rows = [ln.split() for ln in open(ANNOTATIONS / "beats_and_downbeats" / f"{track}.txt") if ln.strip()]
    return np.array([float(r[0]) for r in rows]), np.array([int(r[1]) for r in rows])


def read_segments(track: str) -> list[tuple[float, str]]:
    """[(start time, raw label)] of a track, sorted by time."""
    out = []
    for ln in open(ANNOTATIONS / "segments" / f"{track}.txt"):
        parts = ln.split(None, 1)
        if len(parts) == 2:
            out.append((float(parts[0]), parts[1].strip()))
    return sorted(out, key=lambda x: x[0])


def load_split() -> tuple[dict[str, list[str]], str, str]:
    """(splits, path relative to the repo, sha256) of the probe's Harmonix split file."""
    path = HARMONIX_CACHE / "splits.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: cannot tell train from test songs, refusing to build skeletons")
    raw = path.read_bytes()
    splits = json.loads(raw)
    if not {"train", "val", "test"} <= set(splits):
        raise SystemExit(f"{path}: expected the keys train / val / test")
    return splits, str(path.relative_to(REPO)), hashlib.sha256(raw).hexdigest()


# ── One song ─────────────────────────────────────────────────────────────────


def skeleton_of(track: str, meta: dict[str, str], counts: collections.Counter) -> tuple[dict | None, str]:
    """Skeleton dict of one song, or (None, drop reason)."""
    bt, num = read_beats(track)
    db_idx = np.flatnonzero(num == 1)
    if len(db_idx) < 8:
        return None, "too_few_downbeats"
    bar_beats = np.diff(db_idx)
    main = int(collections.Counter(bar_beats.tolist()).most_common(1)[0][0])
    if main not in (3, 4, 6):
        return None, "unsupported_meter"
    irregular = int(np.sum(bar_beats != main))
    if irregular / len(bar_beats) > MAX_IRREGULAR:
        return None, "meter_changes"
    beat_bpm = 60.0 / float(np.median(np.diff(bt)))
    ts, bpm = {4: ((4, 4), beat_bpm), 3: ((3, 4), beat_bpm), 6: ((6, 8), beat_bpm / 3.0)}[main]

    # Downbeat grid, extended by regular bars past the last annotated downbeat (the last bar and any
    # tail up to the `end` marker).
    db = bt[db_idx]
    bar_s = float(np.median(np.diff(db)))
    segs = read_segments(track)
    t_end = segs[-1][0]
    while db[-1] < t_end + bar_s:
        db = np.append(db, db[-1] + bar_s)

    def snap(t: float) -> int:
        """Index of the downbeat nearest to a time."""
        return int(np.argmin(np.abs(db - t)))

    # Sections with snapped bar ranges.
    secs: list[dict] = []
    for (t0, raw), (t1, _) in zip(segs[:-1], segs[1:]):
        fn, flags = normalise(raw)
        if fn in ("silence", "end"):
            if secs and fn == "silence":
                counts["silence_inside_song"] += 1
            continue
        a, b = snap(t0), snap(t1)
        if abs(db[a] - t0) > 0.1 * bar_s:
            counts["boundaries_off_downbeat"] += 1
        counts["boundaries"] += 1
        if b <= a:
            counts["sections_zero_bars"] += 1
            continue
        if secs and a > secs[-1]["_b"]:  # gap (dropped zero-bar section / silence): previous section absorbs it
            secs[-1]["bars"] += a - secs[-1]["_b"]
        if secs and a < secs[-1]["_b"]:
            a = secs[-1]["_b"]
            if b <= a:
                continue
        secs.append({"fn": fn, "raw": raw, "bars": b - a, "flags": list(flags), "_b": b, "_a": a})
    if not secs:
        return None, "no_sections"

    # Merge tails / pickups: transitions up to 4 bars and 1-bar sections join the previous section.
    merged: list[dict] = []
    for s in secs:
        short = (s["fn"] == "transition" and s["bars"] <= 4) or s["bars"] == 1
        if short and merged:
            merged[-1]["bars"] += s["bars"]
            counts["merged_transition" if s["fn"] == "transition" else "merged_1bar"] += 1
        else:
            merged.append(s)
    if len(merged) > 1 and merged[0]["bars"] == 1:  # 1-bar opening joins the next section
        merged[1]["bars"] += 1
        merged.pop(0)
        counts["merged_1bar"] += 1
    for s in merged:
        if s["fn"] == "transition":  # long transitions are instrumental interludes
            s["fn"] = "inst"
            counts["long_transition_as_inst"] += 1
    start, end = secs[0]["_a"], secs[-1]["_b"]
    n_bars = sum(s["bars"] for s in merged)
    assert n_bars == end - start, (track, n_bars, end - start)
    other = sum(s["bars"] for s in merged if s["fn"] == "other")
    if other / n_bars > MAX_OTHER:
        return None, "unknown_labels"
    for s in merged:
        s.pop("_a"), s.pop("_b")

    duration = float(db[end] - db[start])
    sk = {"id": track, "genre_hx": meta.get("Genre", ""), "bucket": BUCKETS.get(meta.get("Genre", ""), "none"),
          "ts": list(ts), "bpm": round(bpm, 3), "bars": int(n_bars), "duration_s": round(duration, 3),
          "irregular_bars": irregular, "sections": merged, "usable": True}
    if not MIN_S <= duration <= MAX_S:
        sk["usable"], sk["unusable_reason"] = False, "too_long" if duration > MAX_S else "too_short"
    elif len(merged) < MIN_SECTIONS:
        sk["usable"], sk["unusable_reason"] = False, "too_few_sections"
    return sk, ""


# ── Main ─────────────────────────────────────────────────────────────────────


def _write(path, obj) -> None:
    """Atomic JSON write (tmp + rename)."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=None, separators=(",", ":"))
        fh.write("\n")
    os.replace(tmp, path)


def build() -> tuple[list[dict], dict]:
    """All skeletons of the train split plus the statistics dict."""
    splits, split_file, sha = load_split()
    train = sorted(splits["train"])
    heldout = sorted(set(splits["val"]) | set(splits["test"]))
    assert not set(train) & set(heldout), "splits.json: train overlaps val / test"
    with open(ANNOTATIONS / "metadata.csv", newline="") as fh:
        meta = {r["File"]: r for r in csv.DictReader(fh)}
    counts: collections.Counter = collections.Counter()
    dropped: dict[str, list[str]] = collections.defaultdict(list)
    skeletons = []
    for track in train:
        if not (ANNOTATIONS / "segments" / f"{track}.txt").exists():
            dropped["no_annotation"].append(track)
            continue
        sk, reason = skeleton_of(track, meta.get(track, {}), counts)
        if sk is None:
            dropped[reason].append(track)
        else:
            skeletons.append(sk)
    assert not {s["id"] for s in skeletons} & set(heldout)

    per_bucket: dict[str, dict] = {}
    for b in sorted({s["bucket"] for s in skeletons}):
        sel = [s for s in skeletons if s["bucket"] == b]
        use = [s for s in sel if s["usable"]]
        per_bucket[b] = {
            "songs": len(sel), "usable": len(use),
            "unusable": dict(collections.Counter(s["unusable_reason"] for s in sel if not s["usable"])),
            "meters": dict(collections.Counter("%d/%d" % tuple(s["ts"]) for s in use)),
            "hx_genres": dict(collections.Counter(s["genre_hx"] for s in use)),
            "with_irregular_bars": sum(1 for s in use if s["irregular_bars"]),
            "bpm_p10_50_90": [round(float(x), 1) for x in np.percentile([s["bpm"] for s in use], [10, 50, 90])] if use else [],
            "minutes_p10_50_90": [round(float(x) / 60, 2) for x in np.percentile([s["duration_s"] for s in use], [10, 50, 90])] if use else [],
            "distinct_forms": len({tuple((x["fn"], x["bars"]) for x in s["sections"]) for s in use}),
        }
    fn_bars: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for s in skeletons:
        if s["usable"] and s["bucket"] in ("pop", "hiphop", "band"):
            for x in s["sections"]:
                fn_bars[x["fn"]][x["bars"]] += 1
    stats = {
        "schema": SCHEMA, "split_file": split_file, "split_sha256": sha,
        "train_songs": len(train), "heldout_songs": len(heldout), "skeletons": len(skeletons),
        "dropped": {k: len(v) for k, v in sorted(dropped.items())}, "dropped_ids": dict(sorted(dropped.items())),
        "counts": dict(sorted(counts.items())), "per_bucket": per_bucket,
        "section_bars_pop_hiphop_band": {fn: {str(k): v for k, v in sorted(c.items())} for fn, c in sorted(fn_bars.items())},
    }
    return skeletons, {"stats": stats, "heldout": heldout, "split_file": split_file, "sha": sha}


def main() -> None:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--show", type=int, default=0, help="print N example skeletons per bucket")
    args = ap.parse_args()
    skeletons, extra = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write(OUT_DIR / "skeletons.json", {"schema": SCHEMA, "split_file": extra["split_file"],
                                        "split_sha256": extra["sha"], "skeletons": skeletons})
    _write(OUT_DIR / "heldout.json", {"split_file": extra["split_file"], "split_sha256": extra["sha"],
                                      "ids": extra["heldout"]})
    with open(str(OUT_DIR / "stats.json") + ".tmp", "w") as fh:
        json.dump(extra["stats"], fh, indent=1)
    os.replace(str(OUT_DIR / "stats.json") + ".tmp", OUT_DIR / "stats.json")
    st = extra["stats"]
    print(f"train songs {st['train_songs']}, skeletons {st['skeletons']}, dropped {st['dropped']}")
    print("counts", st["counts"])
    for b, d in st["per_bucket"].items():
        print(b, {k: v for k, v in d.items() if k != "hx_genres"})
    for b in sorted(st["per_bucket"]) if args.show else []:
        for s in [x for x in skeletons if x["bucket"] == b and x["usable"]][: args.show]:
            print(f"  {b} {s['id']} {s['bpm']:.0f} bpm {s['duration_s']:.0f}s:",
                  " ".join(f"{x['fn']}{x['bars']}" for x in s["sections"]))


if __name__ == "__main__":
    main()
