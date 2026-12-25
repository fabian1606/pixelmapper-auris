"""Real music for the indirect checks and the viewer: which tracks, and their mels.

Track list (data/gen/pattern/real/tracks.json):
    rec   the user's 8 recordings (data/0*.wav; light marks in tracker/marks/)
    fma   ~100 Free Music Archive tracks, 17 per genre bucket, seeded choice
          (data/gen/real/fma, manifest.csv); the first 3 per genre are shown in the viewer
    fma2  further FMA tracks of the same seeded order (13 more per genre): only for the
          review mode's pool, so the plausibility statistics keep their 102 tracks
    ana   FMA tracks that have offline-analyzer labels (analyze/labels_fma/)
Mels (real/mel/<id>.npz): the Harmonix front end of train/features.py. Real
files are not mastered to one level, and log1p mel is not gain invariant, so
each track gets ONE fixed gain that moves its mean active level to the
Harmonix median (dynamics inside the track stay untouched; live, the existing
StreamingAGC plays this role).

Usage (repo root):
    $PY src/training/gen/pattern/real_tracks.py [--workers 3]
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

from gen.pattern.common import HARMONIX_LEVEL_FILE, REAL, SAMPLES

import features  # noqa: E402  (train/features.py)

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")
PER_GENRE = 17
VIEW_PER_GENRE = 3
POOL_EXTRA_PER_GENRE = 13  # review pool = 8 recordings + up to 30 FMA tracks per genre
SEED = 20261220


def harmonix_level_db() -> float:
    """Median per-track active level of Harmonix (measured by the probe's calibration)."""
    cal = json.loads(HARMONIX_LEVEL_FILE.read_text())
    return float(cal["track_level_db_harmonix"]["p50"])


def select_tracks() -> list[dict]:
    """The track list (deterministic)."""
    out = []
    for wav in sorted(SAMPLES.glob("0*.wav")):
        out.append({"id": wav.stem, "group": "rec", "genre": "", "audio": wav.name, "view": True, "title": wav.stem})
    fma = SAMPLES / "gen" / "real" / "fma"
    rows = [r for r in csv.DictReader((fma / "manifest.csv").open()) if r["decode_ok"] == "True" and not r["error"]]
    rng = random.Random(SEED)
    for g in GENRES:
        cand = sorted((r for r in rows if r["bucket"] == g and (fma / "audio" / f"{r['track_id']}.mp3").exists()),
                      key=lambda r: int(r["track_id"]))
        rng.shuffle(cand)
        for i, r in enumerate(cand[:PER_GENRE + POOL_EXTRA_PER_GENRE]):
            out.append({"id": f"fma-{int(r['track_id']):06d}", "group": "fma" if i < PER_GENRE else "fma2", "genre": g,
                        "view": i < VIEW_PER_GENRE,
                        "audio": f"gen/real/fma/audio/{r['track_id']}.mp3", "title": f"{r['artist']} – {r['title']}",
                        "licence": r["licence"], "url": r["track_url"]})
    have = {t["id"] for t in out}
    for lab in sorted((SAMPLES / "analyze" / "labels_fma").glob("fma-*.json")):
        mp3 = SAMPLES / "analyze" / "fma" / "audio" / f"{lab.stem}.mp3"
        if mp3.exists() and lab.stem not in have:
            meta = json.loads(lab.read_text())["source"]
            out.append({"id": lab.stem, "group": "ana", "genre": meta.get("bucket", ""), "view": True,
                        "audio": f"analyze/fma/audio/{lab.stem}.mp3", "title": meta.get("attribution", lab.stem).split(" (")[0]})
    return out


def make_mel(args: tuple[str, str, float]) -> dict:
    """One audio file -> real/mel/<id>.npz (atomic, skipped when present)."""
    tid, audio, target_db = args
    out = REAL / "mel" / f"{tid}.npz"
    try:
        if out.exists():
            with np.load(out) as z:
                return {"id": tid, "frames": int(z["mel"].shape[0]), "gain_db": float(z["gain_db"]), "skipped": True}
        x, sr = features.load_mono(str(SAMPLES / audio))
        power = features.audio_to_logmel(x, sr, log=False)
        lv = features.frame_levels(power)
        active = lv[lv > features.AGC_SILENT_DB]
        gain = float(np.clip(target_db - active.mean(), -40, 40)) if active.size else 0.0
        mel = np.log1p(power * 10 ** (gain / 10)).astype(np.float16)
        tmp = out.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, mel=mel, gain_db=np.float64(gain), duration=np.float64(len(x) / sr))
        os.replace(tmp, out)
        return {"id": tid, "frames": int(mel.shape[0]), "gain_db": gain}
    except Exception as exc:  # unreadable file: report, keep going
        return {"id": tid, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    (REAL / "mel").mkdir(parents=True, exist_ok=True)
    tracks = select_tracks()
    target = harmonix_level_db()
    # Viewer tracks first, so a preview can be built before the whole list is done.
    jobs = [(t["id"], t["audio"], target) for t in sorted(tracks, key=lambda t: not t["view"])]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
        rows = {r["id"]: r for r in pool.map(make_mel, jobs)}
    ok = []
    for t in tracks:
        r = rows[t["id"]]
        if "error" in r:
            print(f"[real] FAIL {t['id']}: {r['error']}")
            continue
        ok.append({**t, "frames": r["frames"], "gain_db": round(r["gain_db"], 1)})
    tmp = REAL / "tracks.tmp.json"
    tmp.write_text(json.dumps(ok, indent=1, ensure_ascii=False))
    os.replace(tmp, REAL / "tracks.json")
    gains = [t["gain_db"] for t in ok]
    print(f"[real] {len(ok)} tracks ({sum(t['group'] == 'rec' for t in ok)} rec, {sum(t['group'] == 'fma' for t in ok)} fma, "
          f"{sum(t['group'] == 'fma2' for t in ok)} fma2, {sum(t['group'] == 'ana' for t in ok)} ana), target level {target:.1f} dB, gains {min(gains):.1f}..{max(gains):.1f} dB")
    print({t["id"]: t["gain_db"] for t in ok if t["group"] == "rec"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
