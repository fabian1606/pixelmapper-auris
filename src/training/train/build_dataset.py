"""Build the training cache from the Harmonix Set.

Usage (from the repo root):
    data/.tools/venv/bin/python src/training/train/build_dataset.py [--limit N] [--force]
    data/.tools/venv/bin/python src/training/train/build_dataset.py --calibrate

- Writes `data/train/cache/<track>.npz` per track (labels from `labels.py`),
  `splits.json` (seed 0, stratified by genre, 80/10/10) and `stats.json`.
- Idempotent: a track is only rebuilt when its mel file, its annotations or
  `LABEL_VERSION` / the label constants changed (`manifest.json`). Running it
  again later picks up tracks that were missing before.
- Mel files that fail to load are skipped and reported (stats.json → `failed`).
- `--calibrate` measures the dataset-wide p5 / p95 of the raw bar features and
  prints the `CALIB` dict to paste into `labels.py` (also writes calibration.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as L  # noqa: E402

# ── Paths / constants ───────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[3]
HARMONIX = REPO / 'data' / 'train' / 'harmonix'
MEL_DIR = HARMONIX / 'melspecs'
ANN_DIR = HARMONIX / 'annotations'
CACHE = REPO / 'data' / 'train' / 'cache'
LABEL_VERSION = 4  # bump on any change of the label rules that the constants hash misses
SPLIT_SEED = 0
SPLIT_FRACS = (0.8, 0.1, 0.1)
MIN_GENRE_STRATUM = 10  # genres with fewer tracks are stratified together as "Other"


def constants_hash() -> str:
    """Hash of LABEL_VERSION + every upper-case constant in labels.py (rebuild trigger)."""
    items = {k: repr(getattr(L, k)) for k in dir(L) if k.isupper()}
    items['LABEL_VERSION'] = str(LABEL_VERSION)
    return hashlib.sha1(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def track_key(track: str, chash: str) -> str:
    """Rebuild key of one track: constants hash + size/mtime of mel and annotation files."""
    parts = [chash]
    for p in (
        MEL_DIR / f'{track}-mel.npy',
        ANN_DIR / 'beats_and_downbeats' / f'{track}.txt',
        ANN_DIR / 'segments' / f'{track}.txt',
    ):
        st = p.stat()
        parts.append(f'{st.st_size}:{int(st.st_mtime)}')
    return '|'.join(parts)


def load_mel(track: str) -> np.ndarray:
    """Load and validate one (80, T) mel power spectrogram; raises on any problem."""
    mel = np.load(MEL_DIR / f'{track}-mel.npy', allow_pickle=False)
    if mel.ndim != 2 or mel.shape[0] != L.N_MELS or mel.shape[1] < 100:
        raise ValueError(f'bad shape {mel.shape}')
    if not np.isfinite(mel).all() or mel.min() < 0:
        raise ValueError('non-finite or negative values')
    return mel.astype(np.float32)


def available_tracks(meta: dict) -> list[str]:
    """Tracks with a mel file and both annotation files (info.json etc. skipped)."""
    out = []
    for p in sorted(MEL_DIR.glob('*-mel.npy')):
        track = p.name[: -len('-mel.npy')]
        if (ANN_DIR / 'segments' / f'{track}.txt').exists() and (
            ANN_DIR / 'beats_and_downbeats' / f'{track}.txt'
        ).exists():
            out.append(track)
    return out


# ── Workers ─────────────────────────────────────────────────────────────────

_META: dict = {}


def _init(meta: dict) -> None:
    """Pool initialiser: share the metadata table."""
    global _META
    _META = meta


def build_one(args: tuple[str, str]) -> dict:
    """Derive labels for one track and write its npz atomically; returns a summary row."""
    track, key = args
    try:
        mel = load_mel(track)
        ann = L.load_annotations(track, ANN_DIR, _META)
        lab = L.derive_labels(mel, ann)
        tmp = CACHE / f'{track}.tmp.npz'
        np.savez(
            tmp,
            mel=np.log1p(mel.T).astype(np.float16),
            beat=lab.beat, downbeat=lab.downbeat, boundary=lab.boundary,
            state=lab.state, tension=lab.tension, bars_to_drop=lab.bars_to_drop, energy=lab.energy,
            fps=np.float64(L.FPS), bpm=np.float64(ann.bpm),
            track=np.array(track), genre=np.array(ann.genre),
        )
        os.replace(tmp, CACHE / f'{track}.npz')
        return {'track': track, 'ok': True, 'key': key, **summarize(lab, ann.genre)}
    except Exception as exc:  # unreadable / partial mel or broken annotation
        return {'track': track, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}


def summarize(lab: L.TrackLabels, genre: str) -> dict:
    """Per-track label statistics stored in the manifest (feeds stats.json)."""
    counts = np.bincount(lab.state, minlength=5).tolist()
    return {
        'genre': genre,
        'frames': int(len(lab.state)),
        'state_counts': counts,
        'drops': len(lab.debug['drops']),
        'energy_mean': float(lab.energy.mean()),
        'energy_hist': np.histogram(lab.energy, bins=10, range=(0, 1))[0].tolist(),
        'beats': int(lab.beat.sum()), 'downbeats': int(lab.downbeat.sum()), 'boundaries': int(lab.boundary.sum()),
    }


def calib_one(track: str) -> dict | None:
    """Raw bar features of one track for --calibrate (None when unreadable)."""
    try:
        mel = load_mel(track)
        ann = L.load_annotations(track, ANN_DIR, _META)
        return {k: v.tolist() for k, v in L.raw_bar_features(mel, ann).items()}
    except Exception as exc:
        print(f'[calibrate] skip {track}: {exc}')
        return None


# ── Splits / stats ──────────────────────────────────────────────────────────

def make_splits(meta: dict, cached: set[str]) -> dict[str, list[str]]:
    """Seeded, genre-stratified 80/10/10 split over ALL metadata tracks, filtered to cached ones.

    Splitting the full track list (not just what is cached) keeps every track's
    split stable when more tracks arrive later.
    """
    genres = Counter(r.get('Genre', 'Unknown') for r in meta.values())
    strata: dict[str, list[str]] = defaultdict(list)
    for track in sorted(meta):
        g = meta[track].get('Genre', 'Unknown')
        strata[g if genres[g] >= MIN_GENRE_STRATUM else 'Other'].append(track)
    rng = random.Random(SPLIT_SEED)
    out: dict[str, list[str]] = {'train': [], 'val': [], 'test': []}
    for g in sorted(strata):
        tracks = strata[g]
        rng.shuffle(tracks)
        n = len(tracks)
        n_val = max(1, round(n * SPLIT_FRACS[1]))
        n_test = max(1, round(n * SPLIT_FRACS[2]))
        out['val'] += tracks[:n_val]
        out['test'] += tracks[n_val:n_val + n_test]
        out['train'] += tracks[n_val + n_test:]
    return {k: sorted(t for t in v if t in cached) for k, v in out.items()}


def make_stats(rows: list[dict], failed: list[dict], runtime_s: float) -> dict:
    """Dataset statistics: frame shares, drops per track per genre, energy histogram, loss weights."""
    state_tot = np.zeros(5, dtype=np.int64)
    energy_hist = np.zeros(10, dtype=np.int64)
    drops_by_genre: dict[str, list[int]] = defaultdict(list)
    shares_by_genre: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    frames = beats = downbeats = boundaries = 0
    for r in rows:
        sc = np.array(r['state_counts'])
        state_tot += sc
        shares_by_genre[r['genre']] += sc
        energy_hist += np.array(r['energy_hist'])
        drops_by_genre[r['genre']].append(r['drops'])
        frames += r['frames']
        beats += r['beats']
        downbeats += r['downbeats']
        boundaries += r['boundaries']
    share = state_tot / max(state_tot.sum(), 1)
    # Suggested class weights: inverse sqrt frequency, normalised to mean 1 (dampened inverse frequency).
    inv = 1.0 / np.sqrt(np.maximum(share, 1e-6))
    weights = inv / inv.mean()
    all_drops = [d for v in drops_by_genre.values() for d in v]
    return {
        'tracks': len(rows),
        'failed': failed,
        'runtime_s': round(runtime_s, 1),
        'frames': frames,
        'hours': round(frames / L.FPS / 3600, 2),
        'state_share': {L.STATE_NAMES[i]: round(float(share[i]), 4) for i in range(5)},
        'state_loss_weights_inv_sqrt': {L.STATE_NAMES[i]: round(float(weights[i]), 3) for i in range(5)},
        'impulse_share': {
            'beat': round(beats / max(frames, 1), 4),
            'downbeat': round(downbeats / max(frames, 1), 4),
            'boundary': round(boundaries / max(frames, 1), 5),
        },
        'drops_per_track': {
            'all': _dist(all_drops),
            **{g: _dist(v) for g, v in sorted(drops_by_genre.items(), key=lambda kv: -len(kv[1]))},
        },
        'state_share_by_genre': {
            g: {L.STATE_NAMES[i]: round(float(c[i] / max(c.sum(), 1)), 4) for i in range(5)}
            for g, c in sorted(shares_by_genre.items(), key=lambda kv: -kv[1].sum())
        },
        'energy_hist_10': (energy_hist / max(energy_hist.sum(), 1)).round(4).tolist(),
    }


def _dist(v: list[int]) -> dict:
    """Mean / quantiles / histogram of a list of per-track drop counts."""
    a = np.array(v) if v else np.zeros(1)
    return {
        'n': len(v), 'mean': round(float(a.mean()), 2), 'median': float(np.median(a)),
        'zero_share': round(float((a == 0).mean()), 3), 'max': int(a.max()),
        'hist': {str(k): int(c) for k, c in sorted(Counter(a.tolist()).items())},
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--limit', type=int, default=0, help='only the first N tracks (quick runs)')
    ap.add_argument('--force', action='store_true', help='rebuild every track')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--calibrate', action='store_true', help='measure dataset-wide feature percentiles')
    args = ap.parse_args()

    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = L.load_metadata(ANN_DIR / 'metadata.csv')
    tracks = available_tracks(meta)
    if args.limit:
        tracks = tracks[: args.limit]

    if args.calibrate:
        with Pool(args.workers, initializer=_init, initargs=(meta,)) as pool:
            res = [r for r in pool.map(calib_one, tracks, chunksize=4) if r]
        calib = {}
        for k in ('bass_rel', 'perc', 'density', 'high_rel'):
            v = np.concatenate([np.array(r[k]) for r in res])
            v = v[np.isfinite(v)]
            calib[k] = (float(f'{np.percentile(v, 5):.4g}'), float(f'{np.percentile(v, 95):.4g}'))
        (CACHE / 'calibration.json').write_text(json.dumps({'tracks': len(res), 'calib': calib}, indent=2))
        print(f'calibrated on {len(res)} tracks:\nCALIB = {json.dumps(calib, indent=4)}')
        return

    manifest_path = CACHE / 'manifest.json'
    manifest: dict = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    chash = constants_hash()
    todo = []
    for t in tracks:
        try:
            key = track_key(t, chash)
        except OSError:
            continue
        done = manifest.get(t)
        if args.force or not done or done.get('key') != key or not (CACHE / f'{t}.npz').exists():
            todo.append((t, key))
    print(f'{len(tracks)} tracks available, {len(todo)} to build ({args.workers} workers)')

    failed = []
    with Pool(args.workers, initializer=_init, initargs=(meta,)) as pool:
        for i, row in enumerate(pool.imap_unordered(build_one, todo, chunksize=2)):
            if row['ok']:
                manifest[row['track']] = row
            else:
                failed.append({'track': row['track'], 'error': row['error']})
                manifest.pop(row['track'], None)
                print(f'[skip] {row["track"]}: {row["error"]}')
            if (i + 1) % 50 == 0:
                print(f'  {i + 1}/{len(todo)}')
    manifest_path.write_text(json.dumps(manifest))

    cached = {t for t in manifest if (CACHE / f'{t}.npz').exists()}
    splits = make_splits(meta, cached)
    (CACHE / 'splits.json').write_text(json.dumps(splits, indent=1))
    rows = [manifest[t] for t in sorted(cached)]
    stats = make_stats(rows, failed, time.time() - t0)
    stats['splits'] = {k: len(v) for k, v in splits.items()}
    stats['label_version'] = LABEL_VERSION
    stats['constants_hash'] = chash
    (CACHE / 'stats.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ('tracks', 'runtime_s', 'state_share', 'splits')}, indent=1))
    print(f'drops/track all: {stats["drops_per_track"]["all"]}')
    if failed:
        print(f'{len(failed)} tracks failed (see stats.json)')


if __name__ == '__main__':
    main()
