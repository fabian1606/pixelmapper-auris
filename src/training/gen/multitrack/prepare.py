"""Per song: stem features, the mix, beats / bars of the mix and the model input (mel). Every step is resumable.

The mix is the released one when there is one AND it lines up with the stems (loudness curves correlate, a constant
offset is corrected by shifting the STEM features); otherwise the sum of the stems, limited to -1 dB.
Writes stems/<id>.npz, beats/<id>.json, mel/<id>.npz and mix/<id>.mp3 (for listening, and as the audio of record).

Usage (repo root): nice $PY src/training/gen/multitrack/prepare.py [--workers 2] [--source musdb]
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import subprocess
import time
import traceback

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from gen.multitrack.common import BEATS, CATALOG, MEL, OUT, RAW, STEMS, write_json
from gen.multitrack.stem_features import FPS_S, SR, extract, load
from gen.pattern.common import FPS  # noqa: F401  (also puts train/ on sys.path)

MIX = OUT / "mix"
MAX_OFFSET_S = 12.0


def envelope(x: np.ndarray, n: int) -> np.ndarray:
    """Loudness curve (dB, 50 per second, 0.2 s smoothing) of a waveform."""
    hop = SR // FPS_S
    m = min(len(x) // hop, n)
    p = (x[: m * hop].reshape(m, hop, -1) ** 2).mean((1, 2))
    return 10 * np.log10(uniform_filter1d(np.pad(p, (0, n - m)), 10) + 1e-8)


def align(stem_sum: np.ndarray, mix: np.ndarray) -> tuple[float, int]:
    """(correlation, frames the mix is later than the stems) of two loudness curves."""
    n = min(len(stem_sum), len(mix))
    # Changes of the curve, so that a fade or a compressor on the master does not dominate.
    a, b = (np.clip(np.diff(v[:n], prepend=v[0]), -6, 6) for v in (stem_sum, mix))
    k = int(MAX_OFFSET_S * FPS_S)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lags = np.concatenate([np.arange(0, k + 1), np.arange(-k, 0)])
    lag = int(lags[np.argmax(c[lags])])
    x, y = (a[: n - lag], b[lag:]) if lag >= 0 else (a[-lag:n], b[: n + lag])
    return float(np.corrcoef(x, y)[0, 1]), lag


def hidden_mixes(feat: dict) -> list[int]:
    """Stems that are the whole song again: next to the sum of all the others the same level in every band (within
    3 dB after one common gain, mastering makes it louder) and the same loudness curve (r > 0.9). Names do not always
    tell ("01 columbine.wav")."""
    p = 10 ** (feat["band"].astype(np.float32) / 10)
    tot = p.sum(0)
    out = []
    for i in range(len(p)) if len(p) >= 4 else ():
        rest = np.maximum(tot - p[i], 0) + 1e-9
        loud = rest > np.quantile(rest, 0.5, axis=0)
        d = 10 * np.log10((p[i] + 1e-9) / rest)
        gain = np.median([np.median(d[loud[:, b], b]) for b in range(1, d.shape[1])])
        err = [np.median(np.abs(d[loud[:, b], b] - gain)) for b in range(1, d.shape[1])]
        curve = np.corrcoef(np.log(p[i].sum(1) + 1e-8), np.log(rest.sum(1) + 1e-8))[0, 1]
        if gain > -3 and np.mean(np.array(err) < 3) >= 0.75 and curve > 0.9:
            out.append(i)
    return out


def sum_of(song: dict) -> np.ndarray:
    """Sum of all stems (samples, 2), limited by scaling."""
    out = np.zeros((0, 2), np.float32)
    for s in song["stems"]:
        for p in s["paths"]:
            x = load(str(RAW / p))
            if len(x) > len(out):
                out = np.pad(out, ((0, len(x) - len(out)), (0, 0)))
            out[: len(x)] += x  # mono files go to both sides
    peak = float(np.abs(out).max()) + 1e-9
    return out * min(0.89 / peak, 4.0)


def without_hidden_mix(song: dict) -> dict:
    """The song without files found to be its mix (remembered in stems/<id>.mix.json); such a file becomes the mix."""
    f = STEMS / f"{song['id']}.mix.json"
    names = json.loads(f.read_text()) if f.exists() else []
    if not names:
        return song
    found = [s for s in song["stems"] if s["id"] in names]
    return {**song, "stems": [s for s in song["stems"] if s["id"] not in names], "mix": song["mix"] or (found[0]["paths"][0] if found else None)}


def prepare_song(song: dict) -> str:
    """All steps of one song; returns a log line."""
    song = without_hidden_mix(song)
    sid, t0 = song["id"], time.time()
    fs, fb, fm, fx = STEMS / f"{sid}.npz", BEATS / f"{sid}.json", MEL / f"{sid}.npz", MIX / f"{sid}.mp3"
    if fs.exists():  # the song had other stems when it was prepared (download still running): start over
        with np.load(fs) as z:
            if z["ids"].tolist() != [s["id"] for s in song["stems"]]:
                for f in (fs, fb, fm, fx):
                    f.unlink(missing_ok=True)
            elif z["groups"].tolist() != [s["group"] for s in song["stems"]]:  # only the grouping rules changed
                arrays = {**{k: z[k] for k in z.files}, "groups": np.array([s["group"] for s in song["stems"]])}
                tmp = fs.with_name(fs.stem + ".tmp.npz")
                np.savez_compressed(tmp, **arrays)
                os.replace(tmp, fs)
    if not fs.exists():
        extract([{**s, "paths": [str(RAW / p) for p in s["paths"]]} for s in song["stems"]], fs)
    if not (STEMS / f"{sid}.mix.json").exists():
        with np.load(fs) as z:
            names = [str(z["ids"][i]) for i in hidden_mixes({"band": z["band"]})]
        write_json(STEMS / f"{sid}.mix.json", names)
        if names:
            print(f"[prepare] {sid}: {names} is the mix, not a stem", flush=True)
            return prepare_song(song)
    if fb.exists() and fm.exists() and fx.exists():
        return f"{sid}: ready"
    with np.load(fs) as z:
        total = 10 * np.log10(uniform_filter1d((10 ** (z["rms"].astype(np.float64) / 10)).sum(0), 10) + 1e-8)
    kind, corr, lag, x = "sum", None, 0, None
    if song["mix"]:
        x = load(str(RAW / song["mix"]))
        corr, lag = align(total, envelope(x, max(len(total), len(x) // (SR // FPS_S))))
        kind = "release" if corr > 0.5 else "sum"
    if kind == "sum":
        x, lag = sum_of(song), 0
    x = np.broadcast_to(x, (len(x), 2)) if x.shape[1] == 1 else x
    MIX.mkdir(parents=True, exist_ok=True)
    tmp = fx.with_name(sid + ".tmp.mp3")
    sf.write(tmp, np.clip(x, -1, 1), SR, format="MP3")
    os.replace(tmp, fx)

    import features  # train/features.py
    from scipy.signal import resample_poly

    from gen.realism.beats import track_beats

    mono = x.mean(1).astype(np.float32)
    del x
    p = features.audio_to_logmel(mono, SR, log=False)
    lv = features.frame_levels(p)
    g = float(np.clip(-20 - lv[lv > features.AGC_SILENT_DB].mean(), -40, 60))  # as in pattern/listener_data.py
    MEL.mkdir(parents=True, exist_ok=True)
    tmp = fm.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, mel=np.log1p(p * 10 ** (g / 10)).astype(np.float16))
    os.replace(tmp, fm)
    beats, down, tracker = track_beats(resample_poly(mono, 1, 2).astype(np.float32), SR // 2)
    write_json(fb, {"beats": np.round(beats, 4).tolist(), "downbeats": np.round(down, 4).tolist(), "dur": len(mono) / SR, "tracker": tracker,
                    "mix": kind, "mix_corr": corr, "stems_late_s": lag / FPS_S})
    return f"{sid}: {len(song['stems'])} stems, mix {kind} (r {corr if corr is None else round(corr, 2)}, offset {lag / FPS_S:+.2f} s), {len(down)} bars, {time.time() - t0:.0f} s"


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--source", nargs="*")
    ap.add_argument("--part", help="internal: i/n")
    args = ap.parse_args()
    if not args.part and args.workers > 1:
        # Separate processes instead of a pool: a crash or sleep costs one song, a rerun resumes.
        base = [sys.executable, __file__, *(["--source", *args.source] if args.source else [])]
        return max(p.wait() for p in [subprocess.Popen([*base, "--part", f"{i}/{args.workers}"]) for i in range(args.workers)])
    songs = [s for s in json.loads(CATALOG.read_text()) if not args.source or s["source"] in args.source]
    i, n = (int(v) for v in (args.part or "0/1").split("/"))
    for s in songs[i::n]:
        try:
            line = prepare_song(s)
        except Exception:  # noqa: BLE001 - next song; the log says which one failed
            line = f"FAILED {s['id']}: {traceback.format_exc(limit=3)}"
        print(f"[prepare] {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
