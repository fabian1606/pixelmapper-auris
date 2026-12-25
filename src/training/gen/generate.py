"""Generate a set of synthetic tracks: compose -> render -> write files.

One directory per track, `<out>/<track_id>/`:
    mix.flac            mastered stereo mix, 44.1 kHz, 24-bit
    stems/<layer>.flac  one stereo stem per layer (16-bit by default to keep
                        the set small, `--stem-bits 24` for more headroom; the
                        stems sum to the pre-master mix up to that rounding)
    labels.json         label file (schema pmgen-labels/1, see LABELS.md)
    frames_hx.npz       frame labels at 22050/1024 fps
    frames_100.npz      frame labels at 100 fps
    score.json          the full score the audio was rendered from
    score.mid           the same score as a type-1 MIDI file
    render.json         master chain parameters and render statistics
    layer_levels.npz    per layer and bar: pre-master RMS (dB) and share of the bar's power (also with --no-stems)

Track ids are `<genre>_<seed>`; the seed is derived from `--seed-base`, the
genre and the running index, so any subset can be regenerated exactly.
Finished tracks (labels.json present) are skipped, every track is written to
a temporary directory first and renamed when complete, so an interrupted run
resumes with the same command.

Usage (repo root):
    PY=data/.tools/venv/bin/python
    $PY src/training/gen/generate.py --out data/gen/tracks \
        --genres all --per-genre 84 --workers 4
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # -> src/training

import argparse
import json
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")


# ── Seeds and ids ────────────────────────────────────────────────────────────


def track_seed(seed_base: int, genre: str, index: int) -> int:
    """Deterministic per-track seed from base seed, genre and index."""
    return int(seed_base) * 1_000_000 + GENRES.index(genre) * 100_000 + int(index)


def track_id(genre: str, seed: int) -> str:
    """Directory name of a track."""
    return f"{genre}_{seed:09d}"


# ── JSON helpers ─────────────────────────────────────────────────────────────


def _json_default(obj):
    """Make numpy scalars / arrays JSON serialisable."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def write_json(path: str, data) -> None:
    """Write compact JSON (one file per call)."""
    with open(path, "w") as fh:
        json.dump(data, fh, default=_json_default, separators=(",", ":"))


# ── Layer loudness ───────────────────────────────────────────────────────────


def layer_levels(stems: dict, bars: list, sr: int) -> dict:
    """Per layer and bar: RMS of the pre-master stem in dB (`rms_db`, -120 = silent), its peak
    in dB (`peak_db`; short hits have a low RMS over a bar but a high peak) and the layer's share
    of the bar's summed layer power (`share`, 0..1; columns sum to 1 unless the bar is silent).
    Arrays (L, n_bars) float32, rows in the order of `layer_ids`."""
    ids = sorted(stems)
    power = np.zeros((len(ids), len(bars)), dtype=np.float64)
    peak = np.zeros((len(ids), len(bars)), dtype=np.float64)
    for i, lid in enumerate(ids):
        x = stems[lid]
        for b, bar in enumerate(bars):
            a, e = int(round(bar["t"] * sr)), int(round(bar["t_end"] * sr))
            seg = x[max(a, 0):min(e, len(x))]
            if len(seg):
                power[i, b] = float(np.mean(np.square(seg, dtype=np.float64)))
                peak[i, b] = float(np.max(np.abs(seg)))
    total = power.sum(axis=0, keepdims=True)
    share = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
    return {"layer_ids": np.array(ids), "rms_db": (10 * np.log10(np.maximum(power, 1e-12))).astype(np.float32),
            "peak_db": (20 * np.log10(np.maximum(peak, 1e-6))).astype(np.float32), "share": share.astype(np.float32)}


# ── One track ────────────────────────────────────────────────────────────────


def generate_one(genre: str, seed: int, out_dir: str, stems: bool = True, stem_bits: int = 16,
                 scenario: str | None = None, variant: str | None = None) -> dict:
    """Compose, render and write one track; returns a summary row. `scenario` = path of a
    scenario spec (compose/README.md "Scenario controls"), `variant` = "a" / "b" of a paired spec
    (the track directory is then `<genre>_<seed>_<variant>`)."""
    import soundfile as sf

    from gen.compose import compose
    from gen.labels import build_labels, frame_labels, score_to_midi
    from gen.render.mixer import render_score

    tid = track_id(genre, seed) + (f"_{variant}" if variant else "")
    final = os.path.join(out_dir, tid)
    if os.path.exists(os.path.join(final, "labels.json")):
        return {"id": tid, "genre": genre, "seed": seed, "skipped": True}
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)

    t0 = time.time()
    score = compose(genre, seed, scenario=scenario, variant=variant) if scenario else compose(genre, seed)
    t1 = time.time()
    res = render_score(score)
    t2 = time.time()

    # Audio: mix + stems, 24-bit FLAC (lossless; stems sum to pre-master).
    sf.write(os.path.join(tmp, "mix.flac"), res.mix, score.sr, subtype="PCM_24")
    if stems:
        os.makedirs(os.path.join(tmp, "stems"))
        for lid, audio in res.stems.items():
            sf.write(os.path.join(tmp, "stems", f"{lid}.flac"), audio, score.sr, subtype=f"PCM_{stem_bits}")

    # Labels and score.
    labels = build_labels(score)
    write_json(os.path.join(tmp, "labels.json"), labels)
    np.savez_compressed(os.path.join(tmp, "frames_hx.npz"), **frame_labels(score, 22050 / 1024))
    np.savez_compressed(os.path.join(tmp, "frames_100.npz"), **frame_labels(score, 100.0))
    write_json(os.path.join(tmp, "score.json"), score.to_dict())
    score_to_midi(score, os.path.join(tmp, "score.mid"))
    info = {
        "master": res.master_info,
        # Which engine / instrument / samples really played each layer (a "vocal" layer may be a sampled sax).
        "layers": res.layer_info,
        "compose_s": t1 - t0,
        "render_s": t2 - t1,
        "write_s": time.time() - t2,
        "duration_s": score.duration_s,
        "n_layers": len(score.layers),
        "n_notes": sum(len(lay.notes) for lay in score.layers),
    }
    if scenario:  # what the scenario controls wrote (for stratified test sets)
        info["scenarios"] = labels["track"].get("scenarios", [])
        if "pair" in labels["track"]:
            info["pair"] = {k: labels["track"]["pair"][k] for k in ("id", "variant", "kind", "empty")}
    write_json(os.path.join(tmp, "render.json"), info)
    # Measured loudness per layer and bar (pre-master), for label consumers that need "how audible".
    np.savez_compressed(os.path.join(tmp, "layer_levels.npz"), **layer_levels(res.stems, labels["bars"], score.sr))

    # Publish atomically: rename the finished directory.
    shutil.rmtree(final, ignore_errors=True)
    os.rename(tmp, final)
    return {"id": tid, "genre": genre, "seed": seed, "skipped": False, **{k: v for k, v in info.items() if k != "master"}}


def _safe_one(args) -> dict:
    """Worker wrapper: never raise, report the error instead."""
    genre, seed, out_dir, stems, stem_bits, scenario, variant = args
    try:
        return generate_one(genre, seed, out_dir, stems, stem_bits, scenario, variant)
    except Exception as exc:  # keep the batch running, log the failure
        return {"id": track_id(genre, seed) + (f"_{variant}" if variant else ""), "genre": genre, "seed": seed, "error": repr(exc),
                "traceback": traceback.format_exc()}


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Parse arguments and generate the requested tracks."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/gen/tracks")
    ap.add_argument("--genres", default="all", help="comma list or 'all'")
    ap.add_argument("--per-genre", type=int, default=10, help="tracks per genre")
    ap.add_argument("--start", type=int, default=0, help="first index per genre (for sharding)")
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-stems", action="store_true", help="skip writing stems")
    ap.add_argument("--stem-bits", type=int, choices=(16, 24), default=16, help="FLAC bit depth of stems")
    ap.add_argument("--scenario", default=None,
                    help="scenario spec JSON (compose/README.md 'Scenario controls'); a spec with a 'pair' writes two "
                         "tracks per seed, <genre>_<seed>_a and <genre>_<seed>_b")
    args = ap.parse_args()

    genres = GENRES if args.genres == "all" else tuple(g.strip() for g in args.genres.split(","))
    for g in genres:
        if g not in GENRES:
            ap.error(f"unknown genre {g!r}")
    os.makedirs(args.out, exist_ok=True)
    # Interleave genres so a partial run is still balanced.
    variants: tuple = (None,)
    if args.scenario:  # keep the spec next to the tracks it produced
        with open(args.scenario) as fh:
            spec = json.load(fh)
        variants = ("a", "b") if spec.get("pair") else (None,)
        kept = os.path.join(args.out, "scenario_spec.json")
        if not os.path.exists(kept):
            write_json(kept, spec)
    jobs = [(g, track_seed(args.seed_base, g, i), args.out, not args.no_stems, args.stem_bits, args.scenario, v)
            for i in range(args.start, args.start + args.per_genre) for g in genres for v in variants]

    log_path = os.path.join(args.out, "generate_log.jsonl")
    t0 = time.time()
    done = errors = 0
    with open(log_path, "a") as log, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_safe_one, j) for j in jobs]
        for fut in as_completed(futures):
            row = fut.result()
            log.write(json.dumps(row, default=_json_default) + "\n")
            log.flush()
            done += 1
            if "error" in row:
                errors += 1
                print(f"[gen] ERROR {row['id']}: {row['error']}", flush=True)
            elif not row.get("skipped"):
                print(f"[gen] {done}/{len(jobs)} {row['id']} {row['duration_s']:.0f}s audio, "
                      f"compose {row['compose_s']:.1f}s render {row['render_s']:.1f}s "
                      f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    print(f"[gen] finished {done} jobs, {errors} errors, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
