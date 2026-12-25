"""Per-track extraction pipeline with a two-level cache (resumable, parallel).

  front cache  cache/front/<h2>/<sha1>.f<FRONT_VERSION>.npz
               common mel, high-res onset bands, chroma (float16), tracked
               beats / downbeats (audio files only; Harmonix mel is read directly)
  feat cache   cache/feat/<h2>/<sha1>.<variant>.<registry_version>.pkl
               track-level statistics, 16-bar segment statistics, beat-synchronous
               mel patches (CNN input) and tracker accuracy

The key is the SHA-1 of the input file(s), so renamed / moved files hit the
cache and edited files miss it. Variants: "tracked" (beat_this grid), "gt"
(generator ground truth), "human" (Harmonix annotations); transforms such as
the bar shuffle add a suffix ("tracked~shuffle0").
"""

from __future__ import annotations

import hashlib
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from gen.realism import frontend as fe
from gen.realism.beats import tracker_accuracy, track_beats
from gen.realism.feats import compute_all, registry_version
from gen.realism.sources import BENCH_DIR, TrackRef
from gen.realism.trackdata import TrackData, window_mean

FRONT_VERSION = 1
SEGMENT_BARS = 16
CACHE_DIR = os.path.join(BENCH_DIR, "cache")

# ── Hashing / atomic IO ──────────────────────────────────────────────────────


def file_sha1(*paths: str) -> str:
    """SHA-1 over the bytes of one or more files."""
    h = hashlib.sha1()
    for p in paths:
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: str, write_fn) -> None:
    """Writes via a temporary file + rename (no half-written cache entries)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    write_fn(tmp)
    os.replace(tmp, path)


# ── Front end ────────────────────────────────────────────────────────────────


def front_end(ref: TrackRef, sha: str, cache_dir: str) -> dict:
    """Audio -> mel / hr / chroma / tracked beats (cached)."""
    path = os.path.join(cache_dir, "front", sha[:2], f"{sha}.f{FRONT_VERSION}.npz")
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    x, sr = fe.load_audio(ref.audio)
    y = fe.resample_22k(x, sr)
    tb, tdb, tracker = track_beats(y, fe.SR)
    d = {
        "mel": fe.audio_mel(x, sr).astype(np.float16),
        "hr": fe.hr_onset_bands(y).astype(np.float16),
        "chroma": fe.chroma(y).astype(np.float16),
        "beats": tb, "downbeats": tdb, "tracker": np.array(tracker),
    }
    _atomic_write(path, lambda p: np.savez_compressed(open(p, "wb"), **d))
    return d


# ── Track data variants ──────────────────────────────────────────────────────


def build_variants(ref: TrackRef, front: dict | None) -> dict[str, TrackData]:
    """All TrackData variants of a reference (before transforms)."""
    if ref.mel is not None:  # Harmonix: mel + human beats only
        return {"human": TrackData(fe.harmonix_mel(ref.mel), ref.beats, ref.downbeats, "human")}
    mel = front["mel"].astype(np.float32)
    hr = front["hr"].astype(np.float32)
    ch = front["chroma"].astype(np.float32)
    out = {"tracked": TrackData(mel, front["beats"], front["downbeats"], "tracked", hr=hr, chroma=ch)}
    if ref.beats is not None and len(ref.beats) > 8:
        out["gt"] = TrackData(mel, ref.beats, ref.downbeats, "gt", hr=hr, chroma=ch)
    return out


def beat_sync_mel(td: TrackData) -> np.ndarray | None:
    """(n_bars, 16, 80) float16 per-position mean log mel (CNN input), 4/4 only."""
    g = td.grid
    if g is None or g.P != 16 or g.n_bars < 4:
        return None
    return window_mean(td.mel, fe.MEL_FPS, g.lo, g.hi).astype(np.float16)


def segment_features(td: TrackData) -> list[dict]:
    """Statistics of consecutive 16-bar segments (segment-capable features)."""
    g = td.grid
    if g is None:
        return []
    out = []
    for s in range(0, g.n_bars - SEGMENT_BARS + 1, SEGMENT_BARS):
        seg = td.crop(float(g.bar_t0[s]), float(g.bar_t1[s + SEGMENT_BARS - 1]))
        f = compute_all(seg, segment=True)
        if f:
            out.append(f)
    return out


# ── Per-track job ────────────────────────────────────────────────────────────


def process(ref: TrackRef, cache_dir: str = CACHE_DIR, transforms: tuple[str, ...] = ()) -> dict:
    """Features of one track (all variants + requested transforms), cached."""
    from gen.realism.fakes import apply_transform  # local import: avoids a cycle

    t_start = time.time()
    files = [ref.mel] if ref.mel else [ref.audio]
    if ref.source == "harmonix":
        files.append(os.path.join(os.path.dirname(os.path.dirname(ref.mel)), "annotations", "beats_and_downbeats", f"{ref.track_id}.txt"))
    sha = file_sha1(*files)  # front-end key (audio bytes)
    fsha = sha  # feature key: + ground-truth beats of generated tracks
    if ref.beats is not None and ref.source != "harmonix":
        fsha = hashlib.sha1((sha + str(np.round(ref.beats, 4).tolist())).encode()).hexdigest()
    rv = registry_version()
    res: dict = {"key": ref.key, "sha": sha, "variants": {}}
    front = None
    tds: dict[str, TrackData] | None = None
    names = []
    base = ["human"] if ref.mel else ["tracked"] + (["gt"] if ref.beats is not None and len(ref.beats) > 8 else [])
    for v in base:
        names.append(v)
        names += [f"{v}~{t}" for t in transforms]
    for name in names:
        path = os.path.join(cache_dir, "feat", fsha[:2], f"{fsha}.{name}.{rv}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                res["variants"][name] = pickle.load(fh)
            continue
        if tds is None:
            front = None if ref.mel else front_end(ref, sha, cache_dir)
            tds = build_variants(ref, front)
        v, _, tf = name.partition("~")
        if v not in tds:
            continue
        td = tds[v] if not tf else apply_transform(tds[v], tf)
        if td is None:
            continue
        entry = {
            "track": compute_all(td), "segments": segment_features(td), "patch": beat_sync_mel(td),
            "n_bars": 0 if td.grid is None else td.grid.n_bars, "P": 0 if td.grid is None else td.grid.P,
        }
        if v == "tracked" and not tf and ref.beats is not None and front is not None and ref.downbeats is not None:
            entry["tracker_acc"] = tracker_accuracy(ref.beats, ref.downbeats, front["beats"], front["downbeats"])
        _atomic_write(path, lambda p, e=entry: pickle.dump(e, open(p, "wb"), protocol=4))
        res["variants"][name] = entry
    res["seconds"] = time.time() - t_start
    return res


def _job(args):
    """Process-pool wrapper that never raises (errors are returned)."""
    ref, cache_dir, transforms = args
    try:
        return process(ref, cache_dir, transforms)
    except Exception as e:  # noqa: BLE001
        return {"key": ref.key, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}


def extract_all(
    refs: list[TrackRef], workers: int = 4, cache_dir: str = CACHE_DIR,
    transforms: dict[str, tuple[str, ...]] | None = None, log_every: int = 25,
) -> dict[str, dict]:
    """Runs `process` for all refs (<= 4 worker processes), returns key -> result.
    `transforms` maps a ref key to the transforms it needs (fakes)."""
    transforms = transforms or {}
    jobs = [(r, cache_dir, transforms.get(r.key, ())) for r in refs]
    out: dict[str, dict] = {}
    t0 = time.time()
    if workers <= 1:
        for i, j in enumerate(jobs):
            r = _job(j)
            out[r["key"]] = r
            if (i + 1) % log_every == 0:
                print(f"[extract] {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(4, workers)) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for i, f in enumerate(as_completed(futs)):
                r = f.result()
                out[r["key"]] = r
                if (i + 1) % log_every == 0 or i + 1 == len(jobs):
                    print(f"[extract] {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    errs = [r for r in out.values() if "error" in r]
    for r in errs[:5]:
        print(f"[extract] ERROR {r['key']}: {r['error']}")
    if errs:
        print(f"[extract] {len(errs)} tracks failed")
    return out
