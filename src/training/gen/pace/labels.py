"""Pace labels: from the notes (or separate stems) of a song to steps of its pace.

Pace = clear hits per beat of everything that plays a rhythm. Voices, solo instruments, pads, crashes and effects do not count:
they move in phrases, and a singer alone has no pace.

1. hits   times and weights (how much a hit is felt: a kick 1, a closed hat about a half), one per moment (35 ms)
2. beats  hits per beat, each weighted against the strongest around it
3. steps  the best piecewise constant fit of its logarithm (at least a bar per piece): the pace has levels and jumps,
          it does not drift. A beat without hits is "no pulse".

`steps_of(name)` -> Steps with the start, level (log2 of hits per beat) and pulse of every piece.

Usage (repo root): $PY src/training/gen/pace/labels.py            # all songs -> data/gen/pace/labels.json + statistics
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
GEN = REPO / "data" / "gen"
OUT = GEN / "pace"
GENERATED = (GEN / "tracks_v3", GEN / "tracks_v4x")
MULTI = GEN / "multitrack"

# How much a hit of each role is felt; roles that are not here do not count.
ROLE = {"kick": 1, "snare": 1, "clap": 0.9, "rim": 0.7, "tom_low": 0.8, "tom_mid": 0.8, "tom_high": 0.8, "hat_closed": 0.5, "hat_open": 0.55,
        "ride": 0.5, "shaker": 0.35, "perc": 0.5, "tambourine": 0.4, "bass": 0.6, "sub_bass": 0.5, "chords": 0.6, "piano": 0.6, "organ": 0.4,
        "pluck": 0.6, "arp": 0.6, "guitar_strum": 0.65, "guitar_riff": 0.65}
STEM = {"drums": 1.0, "bass": 0.6, "other": 0.65}
KIT = (1.0, 0.9, 0.5)  # lows, middle and highs of a drum stem
RWC_POWER = 0.6  # its weights are loudness shares; felt weights lie closer together
MERGE_S = 0.035
LEAST = 0.12  # a weaker hit is not noticed
AROUND = 8  # beats on each side the strongest hits are looked for in
FLOOR = 0.15  # hits per beat added before the logarithm
NO_PULSE = 0.2  # fewer hits per beat than this over two beats: no pulse
MIN_BEATS = 4
PENALTY = 0.9  # cost of a step (squared error in octaves, summed over beats)
SMALLEST = 0.45  # smaller steps than this (octaves) are none


def merge(t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One hit per moment, as strong as the strongest in it."""
    o = np.argsort(t)
    t, w = t[o], w[o]
    keep_t, keep_w = [], []
    for a, b in zip(t, w):
        if keep_t and a - keep_t[-1] < MERGE_S:
            keep_w[-1] = max(keep_w[-1], b)
        else:
            keep_t.append(a)
            keep_w.append(b)
    t, w = np.array(keep_t), np.array(keep_w)
    return t[w >= LEAST], w[w >= LEAST]


# ── Hits per source ──────────────────────────────────────────────────────────


def generated(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hits and beats of a generated track."""
    s = json.loads((folder / "score.json").read_text())
    t, w = [], []
    for layer in s["layers"]:
        if layer["role"] in ROLE:
            for n in layer["notes"]:
                t.append(n["t"])
                w.append(ROLE[layer["role"]] * (n["vel"] / 0.75) ** 0.8)
    return *merge(np.array(t), np.array(w)), np.array(s["beat_times"])


def stems(song: str, without: tuple[str, ...] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hits and beats of a song with separate stems: peaks of every stem's onset strength against the last and next seconds of
    itself, weighted by how loud it is in the mix. A drum stem counts as three (lows, middle, highs): it may hold the whole kit.
    Checked on generated tracks with stems: 83 % (whole kit in one stem) to 87 % (separate drums) of the beats within half an
    octave of the truth."""
    fps = 50
    with np.load(MULTI / "stems" / f"{song}.npz") as z:
        groups, flux, rms = z["groups"], z["flux"].astype(np.float32), z["rms"].astype(np.float32)
    ref = _slow_max(10 * np.log10((10 ** (rms / 10)).sum(0) + 1e-10))
    t, w = [], []
    for g, f, r in zip(groups, flux, rms):
        if g not in STEM or g in without or r.max() < -60:
            continue
        tops = np.quantile(f, 0.97, axis=0)
        rows = [(f[:, b], k) for b, k in enumerate(KIT) if tops[b] > 0.05 * tops.max()] if g == "drums" else [(f.sum(1), STEM[g])]
        for o, weight in rows:
            o = o / np.maximum(_around(o, fps), 0.2 * np.quantile(o[r > r.max() - 40], 0.97) + 1e-6)
            k = np.arange(2, len(o) - 3)
            peak = k[(o[k] >= 0.2) & (o[k] > o[k - 1]) & (o[k] >= o[k + 1]) & (o[k] > o[k - 2]) & (o[k] >= o[k + 2])]
            # Loudest moment right after the hit against the mix: 30 dB below it nobody hears it.
            loud = np.stack([r[np.minimum(peak + d, len(r) - 1)] for d in range(4)]).max(0)
            t.append(peak / fps)
            w.append(weight * np.minimum(o[peak], 1) ** 0.5 * np.clip(1 + (loud - ref[peak]) / 30, 0, 1))
    beats = json.loads((MULTI / "beats" / f"{song}.json").read_text())["beats"]
    return *merge(np.concatenate(t or [np.zeros(0)]), np.concatenate(w or [np.zeros(0)])), np.array(beats)


def _around(o: np.ndarray, fps: int) -> np.ndarray:
    """What a strong hit is around every moment (+-4 s)."""
    from scipy.ndimage import maximum_filter1d, percentile_filter

    x = maximum_filter1d(percentile_filter(o[::5], 96, size=int(8 * fps / 5)), 5).repeat(5)[: len(o)]
    return np.pad(x, (0, len(o) - len(x)), mode="edge")


def rwc(piece: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hits and beats of an RWC piece from its aligned notes."""
    from gen.pattern.rwc import NOTES, OUT as MADE, voices

    v = voices(str(next((NOTES / "MIDI_aligned").glob(f"*/{piece}.mid"))))
    with np.load(MADE / f"{piece}.npz") as z:
        late = float(z["late"])
    v = [x for x in v if not x.voice]
    t = np.concatenate([x.notes[:, 0] for x in v]) + late
    w = np.concatenate([x.weight * np.minimum(x.notes[:, 3] / max(np.median(x.notes[:, 3]), 1), 1.3) for x in v]) ** RWC_POWER
    rows = [r.split(";") for r in next((NOTES / "beats").glob(f"*/{piece}*")).read_text().split()[1:]]
    return *merge(t, w), np.array([float(r[0]) for r in rows]) + late


def _slow_max(x: np.ndarray, n: int = 200) -> np.ndarray:
    """Maximum over +-n frames."""
    from scipy.ndimage import maximum_filter1d

    return maximum_filter1d(x, 2 * n + 1)


# ── Steps ────────────────────────────────────────────────────────────────────


def density(t: np.ndarray, w: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Weighted hits in every beat (a hit up to 40 ms early belongs to the next one)."""
    b = np.searchsorted(beats - 0.04, t, side="right") - 1
    ok = (b >= 0) & (b < len(beats) - 1)
    b, w = b[ok], w[ok]
    n = len(beats) - 1
    top = np.zeros(n)
    np.maximum.at(top, b, w)
    ref = np.array([np.quantile(top[max(0, i - AROUND) : i + AROUND + 1], 0.8) for i in range(n)])
    return np.bincount(b, np.minimum(w / np.maximum(ref[b], 0.3), 1), n)


def fit(x: np.ndarray, penalty: float = PENALTY, least: int = MIN_BEATS, longest: int = 128) -> list[int]:
    """Starts of the pieces of the best piecewise constant fit (dynamic programming)."""
    n = len(x)
    c, q = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])
    best, prev = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0
    for e in range(least, n + 1):
        a = np.arange(max(0, e - longest), e - least + 1)
        cost = best[a] + q[e] - q[a] - (c[e] - c[a]) ** 2 / (e - a) + penalty
        k = int(np.argmin(cost))
        best[e], prev[e] = cost[k], a[k]
    out, e = [], n
    while e > 0:
        out.append(int(prev[e]))
        e = prev[e]
    return out[::-1]


def steps(t: np.ndarray, w: np.ndarray, beats: np.ndarray) -> list[tuple[float, float, bool]]:
    """[(start in s, log2 of hits per beat, pulse)] of a song."""
    d = density(t, w, beats)
    x = np.log2(d + FLOOR)
    starts = fit(x)
    pieces = [[a, z] for a, z in zip(starts, starts[1:] + [len(x)])]
    level = lambda p: float(np.log2(d[p[0] : p[1]].mean() + 1e-3))  # noqa: E731
    pulse = lambda p: d[p[0] : p[1]].mean() >= NO_PULSE  # noqa: E731
    i = 1
    while i < len(pieces):
        a, b = pieces[i - 1], pieces[i]
        if pulse(a) == pulse(b) and (not pulse(a) or abs(level(a) - level(b)) < SMALLEST):
            pieces[i - 1 : i + 1] = [[a[0], b[1]]]
            i = max(i - 1, 1)
        else:
            i += 1
    out = []
    for p in pieces:
        start = float(beats[p[0]])
        # More hits: it is heard with the first hit off the old grid at the earliest, that is inside this beat; the beat is exact enough.
        out.append((start, level(p), bool(pulse(p))))
    return out


# ── All songs ────────────────────────────────────────────────────────────────


def songs() -> list[tuple[str, str, str]]:
    """(source, name, folder or id) of every song with labels."""
    out = [("generated", p.name, str(p)) for d in GENERATED for p in sorted(d.iterdir()) if (p / "score.json").exists() and (p / "mix.flac").exists()]
    out += [("stems", s["id"], s["id"]) for s in json.loads((MULTI / "catalog.json").read_text()) if (MULTI / "stems" / f"{s['id']}.npz").exists()]
    out += [(kind, f"{s['id']}--{kind}", s["id"]) for s in json.loads((MULTI / "catalog.json").read_text()) for kind in ("voice", "bare") if (OUT / "spectra" / f"{s['id']}--{kind}.npz").exists()]
    out += [("rwc", p.stem, p.stem) for p in sorted((GEN / "pattern" / "external" / "rwc").glob("RWC_*.npz")) if ".tmp" not in p.name]
    return out


def label(song: tuple[str, str, str]) -> dict:
    """Labels of one song."""
    source, name, where = song
    t, w, beats = {"generated": lambda: generated(Path(where)), "stems": lambda: stems(where), "voice": lambda: stems(where), "bare": lambda: stems(where, ("drums", "bass")), "rwc": lambda: rwc(where)}[source]()
    if source == "voice":  # only the singers: no pulse at all
        t, w = t[:0], w[:0]
        return {"source": "stems", "kind": source, "name": name, "where": where, "bpm": 0, "end": round(float(beats[-1]), 3), "beats": np.round(beats, 3).tolist(),
                "steps": [(round(float(beats[0]), 3), -10.0, False)], "hits": [], "weights": []}
    if len(beats) < 16 or len(t) < 16:
        return {"source": source, "name": name, "steps": []}
    kind = {"kind": source} if source == "bare" else {}
    return {"source": "stems" if kind else source, **kind, "name": name, "where": where, "bpm": round(60 / float(np.median(np.diff(beats))), 2), "end": round(float(beats[-1]), 3),
            "beats": np.round(beats, 3).tolist(), "steps": [(round(a, 3), round(b, 3), c) for a, b, c in steps(t, w, beats)],
            "hits": np.round(t, 3).tolist(), "weights": np.round(w, 2).tolist()}


def main() -> int:
    """CLI entry point."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        done = [r for r in pool.map(label, songs(), chunksize=8) if r["steps"]]
    (OUT / "labels.json").write_text(json.dumps(done))
    for source in ("generated", "stems", "rwc"):
        rows = [r for r in done if r["source"] == source and "kind" not in r]
        m = sum(r["end"] - r["beats"][0] for r in rows) / 60
        jump = [(b[1] - a[1]) for r in rows for a, b in zip(r["steps"], r["steps"][1:]) if a[2] and b[2]]
        length = np.concatenate([np.diff([s[0] for s in r["steps"]] + [r["end"]]) for r in rows])
        pulse = np.concatenate([[s[2] for s in r["steps"]] for r in rows])
        lv = np.concatenate([[s[1] for s in r["steps"]] for r in rows])
        print(f"[pace] {source}: {len(rows)} songs, {m:.0f} min | faster {sum(j > 0 for j in jump) / m:.1f} slower {sum(j < 0 for j in jump) / m:.1f} per min, "
              f"size {np.median(np.abs(jump)):.2f} octaves | no pulse {length[~pulse].sum() / length.sum():.0%} | hits per beat "
              + " ".join(f"{2 ** np.average(np.sort(lv[pulse])[int(q * pulse.sum())]):.1f}" for q in (0.1, 0.5, 0.9)) + f" | piece {np.median(length):.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
