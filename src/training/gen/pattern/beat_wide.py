"""More varied songs for the beat network: bands, jazz, quiet and free music, not only steady club music and pop.

Why: on 43 real rock / latin / jazz / world pieces the live "one" of v9 is right to 0.61, Beat This! Live reaches 0.82, while on pop
and dance both are equal. beat_teacher.py keeps a song only when its whole tempo is steady, which removed half of the bands.
Here every song stays and a mask says, moment by moment, where the teacher can be trusted.

    teacher songs  Beat This (offline, `final0`) on the 587 annotated songs and the 377 songs with stems. Its plain peaks and its steady
                   grid (grid.py: gaps filled, bars counted, 3 to 7 beats) must agree in the 9 beats around a moment; beat and bar
                   start are judged apart, so a stretch with sure beats and an unsure "one" still teaches the beats.
    RWC Popular    90 songs with beats set by people; every 5th is development data.
    RWC Genre      never loaded here: the test (gen/review/core-2026-12-25/8_beat.py).

The mask travels in the `state` column (bits below); padding (4) counts as "nothing happens".

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/beat_wide.py     # runs the teacher (resumable), prints a summary
"""

from __future__ import annotations

import os
import sys

_AUTOPILOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _AUTOPILOT)

import collections
import json
import time

import numpy as np

from gen.multitrack.common import MEL as STEM_MEL, SPLIT as STEM_SPLIT
from gen.pattern.common import DATA, FPS, GRID, SAMPLES
from gen.pattern.listener_data import MEL, SPLIT, annotated
from gen.pattern.pattern_data import COL, N_COLS, PTrack

OUT = DATA / "external" / "beat_logits"
STEMS = SAMPLES / "gen" / "multitrack"
BEAT_OK, DOWN_OK, BOUND_OK = 8, 16, 32  # bits of the `state` column
AROUND = 4  # beats on each side that must agree
TOL = 0.07


def songs() -> list[dict]:
    """All teacher songs: id, audio, mel, kind of music, held out or not."""
    frozen = {x.lstrip("0") for x in json.loads(SPLIT.read_text())["held"]}
    rows = [{"id": r["track"], "audio": r["path"], "mel": MEL / f"{r['track']}.npz", "genre": r["genre"], "held": r["track"].lstrip("0") in frozen}
            for r in annotated().values()]
    artists = json.loads(STEM_SPLIT.read_text())["artists"]
    for s in json.loads((STEMS / "catalog.json").read_text()):
        mix = next((p for e in ("mp3", "wav", "flac") if (p := STEMS / "mix" / f"{s['id']}.{e}").exists()), None)
        if mix and (STEM_MEL / f"{s['id']}.npz").exists():
            rows.append({"id": s["id"], "audio": str(mix), "mel": STEM_MEL / f"{s['id']}.npz", "genre": "stems-" + s["source"],
                         "held": artists.get(s["artist"]) == "held_out"})
    return rows


def run_teacher() -> None:
    """Stores Beat This' logits (50 per second) of every song."""
    sys.path.insert(0, os.path.join(_AUTOPILOT, "analyze"))
    import beat_act

    import features

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [r for r in songs() if not (OUT / f"{r['id']}.npz").exists()]
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        x, sr = features.load_mono(r["audio"])
        b, d, _ = beat_act.activations(x.astype(np.float64), sr, "beat teacher")
        tmp = OUT / f"{r['id']}.tmp.npz"
        np.savez_compressed(tmp, beat=b.astype(np.float16), down=d.astype(np.float16), seconds=len(x) / sr)
        os.replace(tmp, OUT / f"{r['id']}.npz")
        if i % 50 == 0 or i == len(todo):
            print(f"[wide] {i}/{len(todo)}, {(time.time() - t0) / i:.1f} s per song", flush=True)


def near(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For every time in a: is one of b within TOL?"""
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    k = np.clip(np.searchsorted(b, a), 1, max(len(b) - 1, 1))
    return np.minimum(np.abs(b[np.minimum(k, len(b) - 1)] - a), np.abs(b[k - 1] - a)) <= TOL


def teacher_labels(rid: str, frames: int) -> np.ndarray:
    """(frames, N_COLS) labels: beats and bar starts of the steady grid, mask where the plain output says the same."""
    sys.path.insert(0, os.path.join(_AUTOPILOT, "analyze"))
    import beat_act
    from grid import grid_from_logits

    lab = np.zeros((frames, N_COLS), np.uint8)
    with np.load(OUT / f"{rid}.npz") as z:
        b, d, sec = z["beat"].astype(np.float32), z["down"].astype(np.float32), float(z["seconds"])
    raw_b, raw_d = beat_act.pick_peaks(b), beat_act.pick_peaks(d)
    g = grid_from_logits(b, d, sec)
    beats, downs = np.asarray(g["beats"], float), np.asarray(g["downbeats"], float)
    if len(beats) < 2 * AROUND + 1:
        return lab
    # Per beat: 1 = both decoders agree. Extra plain peaks between two beats count against the beat before them.
    ok_b = near(beats, raw_b).astype(float)
    for t in raw_b[~near(raw_b, beats)]:
        ok_b[max(np.searchsorted(beats, t) - 1, 0)] = 0
    is_down = near(beats, downs)
    ok_d = (near(beats, raw_d) == is_down).astype(float)  # a "one" both have, or none for both
    kernel = np.ones(2 * AROUND + 1)
    share = lambda v: np.convolve(v, kernel, "same") / np.convolve(np.ones(len(v)), kernel, "same")  # noqa: E731
    sure_b, sure_d = share(ok_b) >= 0.85, (share(ok_b) >= 0.85) & (share(ok_d) >= 0.95)
    edges = np.concatenate([[beats[0] - 0.3], (beats[1:] + beats[:-1]) / 2, [beats[-1] + 0.3]])
    state = COL["state"].start
    for i in range(len(beats)):
        a, z = (min(max(int(round(e * FPS)), 0), frames) for e in edges[i : i + 2])
        lab[a:z, state] |= np.uint8(BEAT_OK * int(sure_b[i]) | DOWN_OK * int(sure_d[i]))
    for name, times in (("beat", beats), ("downbeat", downs)):
        f = np.round(times * FPS).astype(int)
        lab[f[(f >= 0) & (f < frames)], GRID.index(name)] = 1
    return lab


def load_teacher_songs() -> tuple[list[PTrack], list[PTrack]]:
    """(training, development) songs with at least 20 s of trusted beats."""
    train, dev = [], []
    for r in songs():
        if not (OUT / f"{r['id']}.npz").exists():
            continue
        with np.load(r["mel"]) as z:
            mel = z["mel"]
        lab = teacher_labels(r["id"], len(mel))
        if (lab[:, COL["state"].start] & BEAT_OK).astype(bool).sum() < 20 * FPS:
            continue
        (dev if r["held"] else train).append(PTrack(r["id"], mel, lab, False, genre=r["genre"]))
    return train, dev


def load_rwc_beats() -> tuple[list[PTrack], list[PTrack]]:
    """(training, development) songs of RWC Popular with the beats of people."""
    from gen.pattern.rwc import NOTES, OUT as RWC_OUT

    train, dev = [], []
    for path in sorted(RWC_OUT.glob("RWC_P*.npz")):
        with np.load(path) as z:
            mel = z["mel"]
        rows = [x.split(";") for x in next((NOTES / "beats").glob(f"*/{path.stem}*")).read_text().split()[1:]]
        lab = np.zeros((len(mel), N_COLS), np.uint8)
        lab[:, COL["state"].start] = BEAT_OK | DOWN_OK
        for name, times in (("beat", [float(t) for t, _ in rows]), ("downbeat", [float(t) for t, k in rows if int(k) == 1])):
            f = np.round(np.array(times) * FPS).astype(int)
            lab[f[(f >= 0) & (f < len(mel))], GRID.index(name)] = 1
        (dev if int(path.stem[-3:]) % 5 == 0 else train).append(PTrack(path.stem, mel, lab, False, genre="rwc"))
    return train, dev


def weights(tracks: list[PTrack]) -> np.ndarray:
    """Sampling weight per song: trusted length, evened out between kinds of music (square root of what a kind has)."""
    w = np.array([(t.lab[:, COL["state"].start] & BEAT_OK).astype(bool).sum() for t in tracks], np.float64)
    total = collections.Counter()
    for t, x in zip(tracks, w):
        total[t.genre] += x
    return np.array([x / np.sqrt(total[t.genre]) for t, x in zip(tracks, w)])


def main() -> int:
    """Runs the teacher and prints what can be used."""
    run_teacher()
    train, dev = load_teacher_songs()
    rows = collections.defaultdict(list)
    for t in train + dev:
        s = t.lab[:, COL["state"].start]
        rows[t.genre].append(((s & BEAT_OK).astype(bool).mean(), (s & DOWN_OK).astype(bool).mean()))
    have = collections.Counter(r["genre"] for r in songs())
    for g, v in sorted(rows.items()):
        print(f"   {g:16s} songs {len(v):3d}/{have[g]:3d}  trusted time: beats {np.mean([x[0] for x in v]):.0%}, the one {np.mean([x[1] for x in v]):.0%}")
    a, b = load_rwc_beats()
    print(f"[wide] teacher songs {len(train)} training + {len(dev)} development, RWC Popular {len(a)} + {len(b)}", flush=True)
    return 0


assert N_COLS > COL["state"].start

if __name__ == "__main__":
    sys.exit(main())
