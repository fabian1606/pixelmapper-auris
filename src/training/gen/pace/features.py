"""Input of the pace network: a fine spectrum (86 frames per second), because hits 60 ms apart are one blur in the 46 ms frames of
the other networks.

    audio 22.05 kHz -> window 1024, hop 256 -> 48 bands (mean power) -> dB, stored as bytes (half dB steps)
    normalise(): log(1 + 1000 p / reference), reference = 0.2 x the loudest band lately (fades with 10 s): any level, no future

Every song is stored twice: as it is, and played in a random room over a microphone (echo, distance, noise). Songs with separate
stems also give "voice" (only the singers: no pulse at all) and "bare" (without drums and bass) versions.

Usage (repo root): $PY src/training/gen/pace/features.py [--workers 6]       # resumable -> data/gen/pace/spectra/<name>.npz
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import io
import json
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf
import torch

from gen.pace.labels import GEN, MULTI, OUT

SR, WINDOW, HOP, BANDS = 22050, 1024, 256, 48
FPS = SR / HOP
SPEC = OUT / "spectra"
DB_FLOOR = -65.0  # bytes reach up to +62.5 dB; full scale is about +50
COMPRESS, SHARE, TAU_S = 1000.0, 0.2, 10.0
LONGEST_S = 600


def edges() -> np.ndarray:
    """First FFT bin of every band and the end of the last one: linear up to 1 kHz, then logarithmic (Slaney mel)."""
    top = 15 + 27 * np.log(SR / 2 / 1000) / np.log(6.4)
    m = top * (np.arange(BANDS + 1) + 0.5) / (BANDS + 1)
    hz = np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    return np.clip(np.round(hz * WINDOW / SR).astype(int), 1, WINDOW // 2)


EDGES = edges()
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2 * SR / WINDOW


def bands(y: np.ndarray) -> np.ndarray:
    """(T, 48) band power in dB; frame i ends with sample (i + 1) x HOP."""
    y = np.concatenate([np.zeros(WINDOW - HOP), y]).astype(np.float32)
    n = (len(y) - WINDOW) // HOP + 1
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)
    out = np.empty((n, BANDS), np.float32)
    for a in range(0, n, 4096):
        fr = np.lib.stride_tricks.sliding_window_view(y[a * HOP : (min(a + 4096, n) - 1) * HOP + WINDOW], WINDOW)[::HOP]
        p = np.abs(np.fft.rfft(fr * win)) ** 2
        c = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, 1)], 1)
        hi = np.maximum(EDGES[1:], EDGES[:-1] + 1)
        out[a : a + len(p)] = (c[:, hi] - c[:, EDGES[:-1]]) / (hi - EDGES[:-1])
    return 10 * np.log10(out + 1e-11)


def to_bytes(db: np.ndarray) -> np.ndarray:
    """dB -> uint8, half dB steps from DB_FLOOR."""
    return np.clip(np.round((db - DB_FLOOR) * 2), 0, 255).astype(np.uint8)


def to_power(b: torch.Tensor) -> torch.Tensor:
    """uint8 -> power."""
    return torch.pow(10.0, (b.float() / 2 + DB_FLOOR) / 10)


def normalise(p: torch.Tensor) -> torch.Tensor:
    """(B, T, 48) power -> network input, see the header."""
    fade = 1 / (TAU_S * FPS)
    i = torch.arange(p.shape[1], device=p.device) * fade
    peak = torch.exp(torch.cummax(torch.log(p.amax(2) + 1e-11) + i, 1).values - i)
    return torch.log1p(p * (COMPRESS / (SHARE * peak))[..., None])


# ── Room ─────────────────────────────────────────────────────────────────────


def room(y: np.ndarray, seed: int) -> np.ndarray:
    """The song from a loudspeaker in a random room, picked up by a small microphone."""
    r = np.random.default_rng(seed)
    rt, near, snr = np.exp(r.uniform(np.log(0.25), np.log(1.8))), r.uniform(-9, 6), r.uniform(10, 35)
    n = int(rt * 1.1 * SR)
    t = np.arange(n) / SR
    tail = r.standard_normal(n) * 10 ** (-3 * t / rt)
    tail[: int(r.uniform(0.002, 0.012) * SR)] = 0
    for _ in range(r.integers(3, 9)):  # early reflections
        tail[int(r.uniform(0.003, 0.05) * SR)] += r.choice([-1, 1]) * r.uniform(0.5, 3)
    tail = ss.lfilter(*ss.butter(1, r.uniform(2500, 8000), fs=SR), tail)
    h = tail * 10 ** (-near / 20) / np.sqrt((tail**2).sum())
    h[0] += 1
    x = ss.fftconvolve(y, h)[: len(y)]
    x = ss.sosfilt(ss.butter(int(r.integers(1, 4)), [r.uniform(40, 200), r.uniform(6000, 10500)], "band", fs=SR, output="sos"), x)
    noise = ss.sosfilt(ss.butter(1, [r.uniform(80, 400), r.uniform(1500, 8000)], "band", fs=SR, output="sos"), r.standard_normal(len(x)))
    # People: the noise swells and falls.
    swell = np.interp(np.arange(len(x)), np.arange(0, len(x) + SR // 4, SR // 4), np.exp(0.5 * r.standard_normal(len(x) // (SR // 4) + 2))[: len(np.arange(0, len(x) + SR // 4, SR // 4))])
    level = np.sqrt((x**2).mean()) + 1e-9
    x = x / level + noise * swell / noise.std() * 10 ** (-snr / 20)
    k = r.uniform(0.05, 0.6)  # a little or a lot of limiting
    return np.tanh(x * k) / k


# ── Songs ────────────────────────────────────────────────────────────────────


def mono(x: np.ndarray, sr: int) -> np.ndarray:
    """(samples, channels) -> 22.05 kHz mono."""
    x = x.mean(1)
    if sr == SR:
        return x
    import soxr

    return soxr.resample(x, sr, SR)


def read(row: dict) -> np.ndarray:
    """Audio of a labelled song."""
    if row["source"] == "generated":
        return mono(*sf.read(Path(row["where"]) / "mix.flac", dtype="float32", always_2d=True))
    if row["source"] == "stems":
        return mono(*sf.read(MULTI / "mix" / f"{row['where']}.mp3", dtype="float32", always_2d=True))
    box = zipfile.ZipFile(GEN / "melody-sets" / "rwc" / f"RWC-{row['where'][4]}.zip")
    name = next(n for n in box.namelist() if os.path.basename(n).split(".")[0] == row["where"] and n.lower().endswith((".wav", ".flac")) and "__MACOSX" not in n)
    return mono(*sf.read(io.BytesIO(box.read(name)), dtype="float32", always_2d=True))


def write(name: str, y: np.ndarray) -> None:
    """Both versions of a song."""
    y = y[: LONGEST_S * SR]
    y = y / (np.abs(y).max() + 1e-9)
    tmp = SPEC / f"{name}.tmp.npz"
    np.savez_compressed(tmp, clean=to_bytes(bands(y)), room=to_bytes(bands(room(y, zlib.crc32(name.encode())))))
    os.replace(tmp, SPEC / f"{name}.npz")


def one(row: dict) -> dict | None:
    """Features of one labelled song."""
    try:
        if not (SPEC / f"{row['name']}.npz").exists():
            write(row["name"], read(row))
    except Exception as e:  # noqa: BLE001  one broken file must not stop the rest
        print(f"[pace] {row['name']}: {type(e).__name__} {e}", flush=True)
    return None


def part(song: dict) -> None:
    """"voice" and "bare" versions of a song with stems."""
    from gen.multitrack.stem_features import load

    groups = {s["group"] for s in song["stems"]}
    kinds = {"voice": {"vocals"}} | ({"bare": groups - {"drums", "bass"}} if len(groups - {"drums", "bass", "fx"}) >= 2 else {})
    for kind, use in kinds.items():
        name = f"{song['id']}--{kind}"
        if (SPEC / f"{name}.npz").exists():
            continue
        try:
            y = np.zeros(0, np.float32)
            for s in song["stems"]:
                for p in s["paths"] if s["group"] in use else ():
                    x = load(p if os.path.isabs(p) else str(MULTI / "raw" / p)).mean(1)
                    n = max(len(x), len(y))
                    y = np.pad(y, (0, n - len(y))) + np.pad(x, (0, n - len(x)))
            if len(y) >= 60 * 44100 and np.abs(y).max() >= 1e-3:
                write(name, mono(y[:, None], 44100))
        except Exception as e:  # noqa: BLE001
            print(f"[pace] {name}: {type(e).__name__} {e}", flush=True)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    SPEC.mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads((OUT / "labels.json").read_text()) if "kind" not in r]  # the parts have audio of their own
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(one, rows, chunksize=4)):
            if i % 100 == 0:
                print(f"[pace] {i} of {len(rows)} songs", flush=True)
        songs = [s for s in json.loads((MULTI / "catalog.json").read_text()) if any(x["group"] == "vocals" for x in s["stems"])]
        list(pool.map(part, songs, chunksize=2))
    print(f"[pace] done, {len(list(SPEC.glob('*.npz')))} files; now run labels.py again for the parts", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
