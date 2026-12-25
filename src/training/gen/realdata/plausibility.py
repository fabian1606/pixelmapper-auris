"""Light plausibility check of the FMA reference set: tempo per bucket.

Usage (from repo root, after the download):
  $PY src/training/gen/realdata/plausibility.py [--workers 4] [--excerpt 60]

For each verified track the global tempo of a 60 s excerpt around the middle is
estimated with librosa (onset autocorrelation, librosa.feature.tempo), once with the
default 120-BPM prior and once with a flat 60-200 BPM prior; the better flag of both counts. FMA genres are artist-chosen, so this only flags candidates for a
human look; it never removes tracks. Flags:
  ok        tempo inside the bucket's expected range
  octave    tempo x2 or /2 is inside the range (half/double-time ambiguity of the tracker)
  outlier   neither -> listen before trusting the label
Writes plausibility.csv (resumable: already-analysed track ids are skipped).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from gen.realdata import paths

# Expected tempo ranges (BPM) of the *bar-level* pulse per bucket (generous on purpose).
TEMPO_RANGE: dict[str, tuple[float, float]] = {
    "house": (110, 135),
    "techno": (115, 150),
    "dnb": (158, 185),
    "hiphop": (65, 115),
    "pop": (70, 180),
    "band": (70, 200),
}


def analyse(args: tuple[int, str, float, float]) -> dict:
    """Beat-track one excerpt; runs in a worker process."""
    import librosa  # imported in the worker to keep the parent light

    tid, path, duration, excerpt = args
    offset = max(0.0, duration / 2 - excerpt / 2)
    try:
        y, sr = librosa.load(path, sr=22050, mono=True, offset=offset, duration=excerpt)
        # librosa.beat.beat_track segfaults in this env (numba gufunc in the DP tracker), so we
        # use the autocorrelation tempo estimate of the onset envelope (prior centred at 120 BPM).
        # Two estimates: default log-normal prior around 120 BPM (pulls fast music towards 120)
        # and a flat prior over 60-200 BPM (strongest autocorrelation peak).
        from scipy.stats import uniform

        onset = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=sr))[0])
        flat = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=sr, prior=uniform(60, 140)))[0])
        return {"track_id": tid, "tempo_bpm": round(tempo, 1), "tempo_flat_bpm": round(flat, 1), "error": ""}
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        return {"track_id": tid, "tempo_bpm": np.nan, "tempo_flat_bpm": np.nan, "error": str(exc)}


def flag(bucket: str, tempo: float) -> str:
    """ok / octave / outlier classification against TEMPO_RANGE."""
    if not np.isfinite(tempo) or tempo <= 0:
        return "error"
    lo, hi = TEMPO_RANGE[bucket]
    if lo <= tempo <= hi:
        return "ok"
    if lo <= tempo * 2 <= hi or lo <= tempo / 2 <= hi:
        return "octave"
    return "outlier"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--excerpt", type=float, default=60.0, help="seconds analysed around the middle")
    args = ap.parse_args()

    man = pd.read_csv(paths.MANIFEST_CSV)
    man = man[man.crc_ok & man.decode_ok]
    done = pd.read_csv(paths.PLAUSIBILITY_CSV) if paths.PLAUSIBILITY_CSV.exists() else pd.DataFrame()
    done_ids = set(done.track_id) if len(done) else set()
    jobs = [
        (int(r.track_id), str(paths.AUDIO_DIR / f"{r.track_id}.mp3"), float(r.duration_s), args.excerpt)
        for r in man.itertuples()
        if r.track_id not in done_ids
    ]
    print(f"[plaus] {len(man)} verified tracks, {len(jobs)} to analyse", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        new = list(pool.map(analyse, jobs, chunksize=4))
    res = pd.concat([done, pd.DataFrame(new)], ignore_index=True) if new else done
    res = res.drop(columns=[c for c in ("bucket", "artist", "title", "fma_genres", "flag") if c in res])
    res = man[["track_id", "bucket", "artist", "title", "fma_genres"]].merge(res, on="track_id")
    # Best of both estimates: ok beats octave beats outlier.
    rank = {"ok": 0, "octave": 1, "outlier": 2, "error": 3}
    res["flag"] = [
        min(flag(b, t), flag(b, u), key=rank.get) for b, t, u in zip(res.bucket, res.tempo_bpm, res.tempo_flat_bpm)
    ]
    tmp = paths.PLAUSIBILITY_CSV.with_suffix(".tmp")
    res.to_csv(tmp, index=False)
    os.replace(tmp, paths.PLAUSIBILITY_CSV)

    # Per-bucket summary: tempo quartiles + flag counts + a coarse 10-BPM histogram.
    print(res.groupby("bucket").tempo_bpm.describe(percentiles=[0.25, 0.5, 0.75]).round(1).to_string())
    print(res.groupby(["bucket", "flag"]).size().unstack(fill_value=0).to_string())
    bins = np.arange(60, 211, 10)
    for b, g in res.groupby("bucket"):
        h, _ = np.histogram(g.tempo_flat_bpm.dropna(), bins=bins)  # flat prior: less pulled to 120
        print(f"{b:7s} " + " ".join(f"{int(e)}:{c}" for e, c in zip(bins[:-1], h) if c))
    out = res[res.flag == "outlier"].sort_values(["bucket", "tempo_bpm"])
    print(f"[plaus] outliers ({len(out)}):\n{out[['bucket', 'track_id', 'tempo_bpm', 'tempo_flat_bpm', 'artist', 'title', 'fma_genres']].to_string(index=False)}")


if __name__ == "__main__":
    main()
