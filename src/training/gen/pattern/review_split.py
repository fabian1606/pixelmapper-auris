"""Review mode: the split of the real-music pool into TRAIN songs and held-out TEST songs.

Made once (review/split.json) and never changed afterwards: about a quarter of
the songs of every genre and two of the user's recorded songs are TEST. A test
song is used for nothing but measuring: its answers and tap curves are never
trained on, never used to refit a threshold, to re-rank candidates, to mine
hard examples or for consistency training on unlabelled audio. Everything that
learns from real music must go through `train_only` / `assert_trainable`.

The unit is the SONG, not the spot: two recordings of the same song (the
studio and the live version of "Let Her Go") are one song and fall on the same side.

Usage (repo root):
    $PY src/training/gen/pattern/review_split.py            # make the split if it does not exist, print it
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
import random
import re
import time
from collections import Counter
from pathlib import Path

from gen.pattern.common import DATA, REAL

SPLIT = DATA / "review" / "split.json"
TEST_SHARE = 0.25  # of the songs of every genre
TEST_RECORDED_SONGS = 2
SEED = 20261221
POOL_GROUPS = ("rec", "fma", "fma2")


def song_of(track_id: str) -> str:
    """Song key of a track: recordings lose their number and a trailing "-live" (two takes of one song = one song)."""
    m = re.match(r"^\d{2}-(.+?)(-live)?$", track_id)
    return f"rec:{m.group(1)}" if m else track_id


def make_split(tracks: list[dict], seed: int = SEED) -> dict:
    """Random split by song, stratified by genre. Returns {"test_songs": [...], "test_tracks": [...], ...}."""
    rng = random.Random(seed)
    by_genre: dict[str, list[str]] = {}
    for t in tracks:
        if t["group"] in POOL_GROUPS:
            by_genre.setdefault(t.get("genre") or "recording", []).append(song_of(t["id"]))
    test: list[str] = []
    for genre, songs in sorted(by_genre.items()):
        songs = sorted(set(songs))
        rng.shuffle(songs)
        n = TEST_RECORDED_SONGS if genre == "recording" else max(1, round(len(songs) * TEST_SHARE))
        test += songs[:n]
    test_set = set(test)
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed, "unit": "song", "test_songs": sorted(test_set),
            "test_tracks": sorted(t["id"] for t in tracks if t["group"] in POOL_GROUPS and song_of(t["id"]) in test_set)}


def load_split(path: Path | None = None) -> dict:
    """The stored split (made on first use)."""
    path = path or SPLIT
    if not path.exists():
        split = make_split(json.loads((REAL / "tracks.json").read_text()))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(split, indent=1))
        os.replace(tmp, path)
    return json.loads(path.read_text())


def is_test(track_id: str, split: dict | None = None) -> bool:
    """True when the track belongs to a held-out test song."""
    return song_of(track_id) in set((split or load_split())["test_songs"])


def split_of(track_id: str, split: dict | None = None) -> str:
    """"test" or "train"."""
    return "test" if is_test(track_id, split) else "train"


def assert_trainable(track_ids, split: dict | None = None) -> None:
    """Raises when any of the tracks is a test song. Call before anything learns from real-music labels or audio."""
    split = split or load_split()
    bad = sorted({t for t in track_ids if is_test(t, split)})
    if bad:
        raise ValueError(f"refusing to train / refit / mine on held-out test songs: {bad[:5]}{' …' if len(bad) > 5 else ''}")


def train_only(records: list[dict], split: dict | None = None, key: str = "track") -> list[dict]:
    """Records (answers, takes, candidates, tracks) of train songs only."""
    split = split or load_split()
    return [r for r in records if not is_test(r[key], split)]


if __name__ == "__main__":
    s = load_split()
    tracks = {t["id"]: t for t in json.loads((REAL / "tracks.json").read_text())}
    print(f"[split] {len(s['test_songs'])} test songs, {len(s['test_tracks'])} test tracks, made {s['created']}")
    print("  test tracks per genre:", dict(Counter(tracks[t].get("genre") or "recording" for t in s["test_tracks"])))
    print("  recordings in test:", [t for t in s["test_tracks"] if tracks[t]["group"] == "rec"])
