"""Convert a generated track set into the Harmonix cache format (CONTRACT.md).

For every `<set>/<track_id>/` with mix.flac + labels.json:
    mel       = log1p mel of mix.flac with the EXACT Harmonix front end of
                train/features.py (`audio_to_logmel`: mono mean, kaiser_best
                resampling to 22050 Hz, centred STFT 2048/1024, Slaney mel 80);
                offline, no AGC, optional FIXED gain (--gain-db) for all tracks
    beat / downbeat / boundary from score.json (else labels.json) times (nearest frame;
                boundaries = section starts without t=0 and the end)
    state / tension / bars_to_drop / energy: placeholders (0 / 0 / -1 / 0);
                the probe does not train these heads
Output: data/gen/probe/cache/<name>/<track_id>.npz + splits.json
(80/10/10 by track-id hash, the train/data.py fallback rule) + build.json.

If frames_hx.npz exists, its beat/downbeat/boundary frames are compared with
ours and mismatches are reported (not used).

`--calibrate` compares the mean band profile / level of the converted mels
with Harmonix and writes calibration.json / calibration.md in the cache dir.

Usage (repo root):
    PY=data/.tools/venv/bin/python
    $PY src/training/gen/probe/build_gen_cache.py --set data/gen/tracks --workers 4 --calibrate
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen.probe.common import FPS, GEN_CACHES, HEADS
from gen.probe.gen_labels import impulses, parse_labels

import features  # noqa: E402  (train/features.py, read-only)
from data import _hash_split  # noqa: E402  (train/data.py fallback split rule)


# ── One track ────────────────────────────────────────────────────────────────


def convert_track(args: tuple[str, str, float]) -> dict:
    """Converts one track dir into `<out_dir>/<id>.npz` (atomic). Returns a
    summary row (or an error row)."""
    track_dir, out_dir, gain_db = args
    tid = Path(track_dir).name
    out = Path(out_dir) / f"{tid}.npz"
    try:
        if out.exists():
            with np.load(out) as z:
                if "gain_db" in z and abs(float(z["gain_db"]) - gain_db) < 1e-9:
                    return {"track": tid, "skipped": True, "frames": int(z["mel"].shape[0])}
        x, sr = features.load_mono(str(Path(track_dir) / "mix.flac"))
        mel = features.audio_to_logmel(x * 10 ** (gain_db / 20), sr)
        n = mel.shape[0]
        lab = json.loads((Path(track_dir) / "labels.json").read_text())
        # score.json (= Score.to_dict(): beat_times, downbeat_times, sections[].t_start,
        # tempo_bpm, genre) is the authoritative source while LABELS.md is in flux;
        # its keys override labels.json.
        score_path = Path(track_dir) / "score.json"
        if score_path.exists():
            score = json.loads(score_path.read_text())
            lab = {**lab, **{k: score[k] for k in ("beat_times", "downbeat_times", "sections", "tempo_bpm", "genre")
                             if k in score}}
            lab.pop("boundary_times", None)  # sections of the score define the boundaries
        ev = parse_labels(lab, len(x) / sr, tid)
        arrays = {
            "mel": mel.astype(np.float16),
            "beat": impulses(ev.beats, n),
            "downbeat": impulses(ev.downbeats, n),
            "boundary": impulses(ev.boundaries, n),
            # Placeholders so train/data.py loads the file unchanged.
            "state": np.zeros(n, np.uint8),
            "tension": np.zeros(n, np.float32),
            "bars_to_drop": np.full(n, -1.0, np.float32),
            "energy": np.zeros(n, np.float32),
            "fps": np.float64(FPS), "bpm": np.float64(ev.bpm),
            "track": np.str_(tid), "genre": np.str_(ev.genre), "gain_db": np.float64(gain_db),
        }
        row = {"track": tid, "frames": n, "genre": ev.genre, "bpm": ev.bpm,
               **{k: int(arrays[k].sum()) for k in HEADS}}
        row["frames_hx"] = compare_frames_hx(Path(track_dir) / "frames_hx.npz", arrays)
        tmp = out.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, out)
        return row
    except Exception as exc:  # broken / partial track: report, keep going
        return {"track": tid, "error": f"{type(exc).__name__}: {exc}"}


def compare_frames_hx(path: Path, arrays: dict) -> dict | None:
    """Agreement of our impulse frames with the generator's frames_hx.npz:
    per head, events of ours with no generator event within +-1 frame, and
    the length difference."""
    if not path.exists():
        return None
    res: dict = {}
    with np.load(path, allow_pickle=False) as z:
        for k in HEADS:
            if k not in z:
                continue
            theirs = np.nonzero(np.asarray(z[k]) > 0)[0]
            ours = np.nonzero(arrays[k])[0]
            miss = sum(1 for f in ours if theirs.size == 0 or np.abs(theirs - f).min() > 1)
            res[k] = {"ours": int(ours.size), "theirs": int(theirs.size), "ours_unmatched": int(miss)}
            res["len_diff"] = int(np.asarray(z[k]).shape[0] - arrays[k].shape[0])
    return res


# ── Level calibration ────────────────────────────────────────────────────────


def _level_stats(mels: list[np.ndarray]) -> dict:
    """Band profile (features._profile) + per-track mean active level (dB)."""
    prof = features._profile(mels)
    levels = []
    for m in mels:
        lv = features.frame_levels(np.expm1(m.astype(np.float64)))
        lv = lv[lv > features.AGC_SILENT_DB]
        if lv.size:
            levels.append(float(np.mean(lv)))
    return {"profile": prof, "track_levels": np.asarray(levels)}


def calibrate(gen_dir: Path, harmonix_dir: Path, n_hx: int = 200) -> dict:
    """Compares generated vs Harmonix log-mel level / spectral shape."""
    hx_files = sorted(harmonix_dir.glob("*.npz"))[:: max(1, len(list(harmonix_dir.glob("*.npz"))) // n_hx)][:n_hx]
    gen_files = sorted(gen_dir.glob("*.npz"))
    load = lambda f: np.load(f)["mel"][::4].astype(np.float32)  # noqa: E731 - every 4th frame (RAM)
    hx = _level_stats([load(f) for f in hx_files])
    gen = _level_stats([load(f) for f in gen_files])
    hp, gp = hx["profile"], gen["profile"]
    diff = gp["shape"] - hp["shape"]
    res = {
        "n_harmonix": len(hx_files), "n_gen": len(gen_files),
        # Level: median over bands 5..59 of the band-median dB difference (features.verify).
        "level_offset_db": float(np.median(gp["db50"][5:60] - hp["db50"][5:60])),
        "track_level_db_harmonix": _pct(hx["track_levels"]),
        "track_level_db_gen": _pct(gen["track_levels"]),
        "shape_corr": float(np.corrcoef(gp["shape"], hp["shape"])[0, 1]),
        "shape_residual_rms_db": float(np.sqrt(np.mean((diff - diff.mean()) ** 2))),
        "bands": [0, 5, 10, 20, 30, 40, 50, 60, 70, 79],
    }
    for name, p in (("harmonix", hp), ("gen", gp)):
        res[f"mean_log1p_{name}"] = [round(float(p["mean"][b]), 3) for b in res["bands"]]
        res[f"shape_db_{name}"] = [round(float(p["shape"][b]), 2) for b in res["bands"]]
        res[f"mean_log1p_all_{name}"] = float(p["mean"].mean())
    # Gain suggestion from the broadband track level (features.frame_levels, bands
    # 5..59 = the AGC's level measure); the band-median offset above mixes level
    # with spectral tilt (a bass-heavy mix has a lower band-median at equal level).
    if hx["track_levels"].size and gen["track_levels"].size:
        off = float(np.median(gen["track_levels"]) - np.median(hx["track_levels"]))
    else:
        off = 0.0
    res["track_level_offset_db"] = round(off, 2)
    res["suggested_gain_db"] = round(-off, 1) if abs(off) > 3.0 else 0.0
    return res


def _pct(v: np.ndarray) -> dict:
    """p10 / p50 / p90 of a vector (rounded)."""
    if v.size == 0:
        return {}
    return {f"p{q}": round(float(np.percentile(v, q)), 2) for q in (10, 50, 90)}


def calibration_md(c: dict) -> str:
    """Human-readable calibration report."""
    b = c["bands"]
    row = lambda name, vals: f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |"  # noqa: E731
    return "\n".join([
        "# Level calibration: generated vs Harmonix log-mel", "",
        f"- tracks: {c['n_gen']} generated, {c['n_harmonix']} Harmonix (every 4th frame)",
        f"- level offset (median over bands 5..59 of band-median dB, gen - Harmonix): **{c['level_offset_db']:+.1f} dB**",
        f"- per-track mean active level dB (bands 5..59, AGC measure): Harmonix {c['track_level_db_harmonix']}, "
        f"gen {c['track_level_db_gen']} -> median offset **{c['track_level_offset_db']:+.1f} dB**",
        f"- spectral shape (gain independent): corr {c['shape_corr']:.3f}, residual rms {c['shape_residual_rms_db']:.2f} dB",
        f"- mean log1p over all bands: Harmonix {c['mean_log1p_all_harmonix']:.3f}, gen {c['mean_log1p_all_gen']:.3f}",
        f"- suggested fixed gain (only if the track-level offset exceeds 3 dB): {c['suggested_gain_db']:+.1f} dB (`--gain-db`)", "",
        "| band | " + " | ".join(str(i) for i in b) + " |", "|---" * (len(b) + 1) + "|",
        row("mean log1p Harmonix", c["mean_log1p_harmonix"]), row("mean log1p gen", c["mean_log1p_gen"]),
        row("shape dB Harmonix", c["shape_db_harmonix"]), row("shape dB gen", c["shape_db_gen"]), "",
    ])


# ── Main ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="generated set dir (<set>/<track_id>/mix.flac)")
    ap.add_argument("--name", default=None, help="cache name (default: set dir name)")
    ap.add_argument("--out", default=str(GEN_CACHES), help="parent dir of the caches")
    ap.add_argument("--gain-db", type=float, default=0.0, help="fixed gain applied to every track (dB)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="convert at most N tracks (debug)")
    ap.add_argument("--calibrate", action="store_true", help="level / band profile vs Harmonix")
    ap.add_argument("--harmonix", default=str(Path(__file__).resolve().parents[4] / "data" / "train" / "cache"))
    args = ap.parse_args(argv)

    set_dir = Path(args.set)
    out_dir = Path(args.out) / (args.name or set_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in set_dir.iterdir() if (d / "labels.json").exists() and (d / "mix.flac").exists())
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"[gen-cache] {len(dirs)} tracks in {set_dir} -> {out_dir} (gain {args.gain_db:+.1f} dB)")
    t0 = time.time()
    rows = []
    jobs = [(str(d), str(out_dir), args.gain_db) for d in dirs]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
        for i, row in enumerate(pool.map(convert_track, jobs), 1):
            rows.append(row)
            if "error" in row:
                print(f"[gen-cache] FAIL {row['track']}: {row['error']}")
            if i % 25 == 0 or i == len(jobs):
                print(f"[gen-cache] {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

    # Splits: train/data.py hash rule on the track id (stable as the set grows).
    names = sorted(p.stem for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    splits = {"train": [], "val": [], "test": []}
    for n in names:
        splits[_hash_split(n)].append(n)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=1))
    ok = [r for r in rows if "error" not in r]
    mismatch = [r for r in ok if r.get("frames_hx") and any(
        isinstance(v, dict) and v["ours_unmatched"] for v in r["frames_hx"].values())]
    info = {"set": str(set_dir), "gain_db": args.gain_db, "n_tracks": len(names), "failed": [r for r in rows if "error" in r],
            "splits": {k: len(v) for k, v in splits.items()}, "runtime_s": round(time.time() - t0, 1),
            "hours": round(sum(r["frames"] for r in ok) / FPS / 3600, 2),
            "frames_hx_mismatch_tracks": [r["track"] for r in mismatch]}
    (out_dir / "build.json").write_text(json.dumps(info, indent=1))
    print(f"[gen-cache] done: {info['n_tracks']} tracks, {info['hours']} h, splits {info['splits']}, "
          f"{len(info['failed'])} failed, {len(mismatch)} frames_hx mismatches")
    if args.calibrate and names:
        c = calibrate(out_dir, Path(args.harmonix))
        (out_dir / "calibration.json").write_text(json.dumps(c, indent=1))
        (out_dir / "calibration.md").write_text(calibration_md(c))
        print(calibration_md(c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
