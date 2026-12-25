"""Prepares real songs for annotation by a listening language model.

Every song becomes a folder with an anonymous id (no title, no tags):
    songs/<id>/00.wav, 01.wav ...  18 s excerpts, mono 11025 Hz (what the model's audio input accepts), gap-free
    songs/<id>/overview.png        spectrogram + level in four bands with a 10 s time grid
batches/NN.json lists the ids of one batch: 18 songs, every genre alike, plus one hidden control (a
generated test track with exact labels) and, in every second batch, one song an earlier batch had too
(self-consistency). The key (id -> track) lies outside the work folder: pattern/external/astra_key.json.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/astra_prep.py [--first-batches 4]   (resumable)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen.pattern.common import DATA, GEN_MEL_CACHE, GEN_TRACKS, SAMPLES

WORK = SAMPLES / "gen" / "astra-labels"
KEY = DATA / "external" / "astra_key.json"
FMA = SAMPLES / "gen" / "real" / "fma"
SR, CHUNK_S, PER_BATCH = 11025, 18, 18
GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")


def plan() -> tuple[dict, list[list[str]]]:
    """id -> {track, path, genre, kind} and the batches (fixed by the seed)."""
    if KEY.exists():
        d = json.loads(KEY.read_text())
        return d["key"], d["batches"]
    rng = random.Random(11)
    rows = list(csv.DictReader((FMA / "manifest.csv").open()))
    col = next(c for c in ("bucket", "genre") if c in rows[0])
    files = {p.stem.lstrip("0"): p for p in FMA.rglob("*.mp3")}
    pools = {g: [r for r in rows if r[col] == g and str(r["track_id"]).lstrip("0") in files] for g in GENRES}
    for p in pools.values():
        rng.shuffle(p)
    order = []  # genres in turn, so the work is balanced wherever it stops
    while any(pools.values()):
        order += [pools[g].pop() for g in GENRES if pools[g]]
    test = json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"]
    controls = []
    by = {g: rng.sample(s, len(s)) for g in GENRES for s in [sorted(n for n in test if n.startswith(g + "_"))]}
    while any(by.values()):
        controls += [by[g].pop() for g in GENRES if by[g]]
    ids = rng.sample(range(1000, 9999), 900)
    key, batches = {}, []

    def add(entry: dict) -> str:
        i = f"s{ids.pop()}"
        key[i] = entry
        return i

    for n, k in enumerate(range(0, len(order), PER_BATCH)):
        batch = [add({"kind": "real", "track": str(r["track_id"]), "path": str(files[str(r["track_id"]).lstrip("0")]), "genre": r[col]})
                 for r in order[k : k + PER_BATCH]]
        c = controls[n % len(controls)]
        batch.append(add({"kind": "control", "track": c, "path": str(GEN_TRACKS / c / "mix.flac"), "genre": c.split("_")[0]}))
        if n % 2 == 1:
            src = key[rng.choice([i for i in batches[-1] if key[i]["kind"] == "real"])]
            batch.append(add({**src, "kind": "repeat"}))
        rng.shuffle(batch)
        batches.append(batch)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"key": key, "batches": batches}, indent=1))
    return key, batches


def prepare(job: tuple[str, str]) -> str:
    """Excerpts and overview of one song."""
    import librosa
    import matplotlib
    import soundfile as sf

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    i, path = job
    out = WORK / "songs" / i
    if (out / "overview.png").exists():
        return i
    out.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    s = np.abs(librosa.stft(x, n_fft=4096, hop_length=2048))
    y = librosa.resample(x, orig_sr=sr, target_sr=SR)
    y = y / max(np.percentile(np.abs(y), 99.95), 1e-4) * 0.9
    for k in range(0, len(y), CHUNK_S * SR):
        part = y[k : k + CHUNK_S * SR]
        if len(part) > SR // 2:
            sf.write(out / f"{k // (CHUNK_S * SR):02d}.wav", np.clip(part, -1, 1), SR, subtype="PCM_16")
    f = np.fft.rfftfreq(4096, 1 / sr)
    t = np.arange(s.shape[1]) * 2048 / sr
    fig, (a, b) = plt.subplots(2, 1, figsize=(max(14, t[-1] / 14), 6), sharex=True)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=s**2, sr=sr, n_mels=80), ref=np.max)
    a.pcolormesh(t, np.arange(80), mel, vmin=-60, vmax=0, cmap="magma", rasterized=True)
    for lo, hi in ((20, 120), (120, 600), (600, 3000), (3000, 12000)):
        e = np.sqrt((s[(f >= lo) & (f < hi)] ** 2).mean(0) + 1e-12)
        b.plot(t, 20 * np.log10(np.convolve(e, np.ones(9) / 9, "same") + 1e-6), lw=0.8, label=f"{lo}-{hi} Hz")
    b.legend(loc="lower right", fontsize=7)
    for ax in (a, b):
        ax.set_xticks(np.arange(0, t[-1], 10))
        ax.grid(alpha=0.35)
    b.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(out / "overview.tmp.png", dpi=65)
    plt.close(fig)
    os.replace(out / "overview.tmp.png", out / "overview.png")
    return i


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first-batches", type=int, default=0, help="prepare only the first N batches")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    key, batches = plan()
    (WORK / "batches").mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    use = batches[: args.first_batches] if args.first_batches else batches
    with ProcessPoolExecutor(args.workers) as pool:
        for n, b in enumerate(use, 1):
            list(pool.map(prepare, [(i, key[i]["path"]) for i in b]))
            (WORK / "batches" / f"{n:02d}.json").write_text(json.dumps(b))
            print(f"[astra-prep] batch {n:02d}/{len(use)} ready", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
