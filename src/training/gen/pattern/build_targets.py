"""Build the pattern targets of every generated track that has a mel in the
probe cache: data/gen/pattern/targets/<track>.npz (imp, act,
state, reg; see targets.py) plus stats.json (event counts, tension material
per genre). Resumable (finished files are skipped), atomic writes, <= 4 workers.

Usage (repo root):
    $PY src/training/gen/pattern/build_targets.py [--workers 4] [--force]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen.pattern.common import EVENTS, FRAMES, GEN_MEL_CACHE, GEN_TRACKS, REGS, TARGETS
from gen.pattern.targets import build_targets


def convert(args: tuple[str, str, str, str, bool]) -> dict:
    """One track -> targets npz + side-car json (devices, per-track numbers). Returns the side-car row."""
    tid, mel_dir, set_dir, out_dir, force = args
    out = Path(out_dir) / f"{tid}.npz"
    side = Path(out_dir) / f"{tid}.json"
    try:
        if out.exists() and side.exists() and not force:
            return json.loads(side.read_text())
        with np.load(Path(mel_dir) / f"{tid}.npz") as z:
            n = int(z["mel"].shape[0])
        labels = json.loads((Path(set_dir) / tid / "labels.json").read_text())
        with np.load(Path(set_dir) / tid / "frames_hx.npz") as z:
            frames = {k: np.asarray(z[k]) for k in ("state", "section_energy")}
        lv_path = Path(set_dir) / tid / "layer_levels.npz"
        levels = None
        if lv_path.exists():
            with np.load(lv_path) as z:
                levels = {k: np.asarray(z[k]) for k in ("layer_ids", "rms_db", "peak_db")}
        tg = build_targets(labels, n, frames, levels)
        devs = tg.pop("devices")
        tmp = out.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **tg)
        os.replace(tmp, out)
        ten = tg["reg"][REGS.index("tension")] / 255.0
        bar_len = float(np.median([b["t_end"] - b["t"] for b in labels["bars"]]))
        row = {
            "track": tid, "genre": labels["track"]["genre"], "frames": n, "n_bars": len(labels["bars"]), "bar_len": bar_len,
            "events": {e: int((tg["imp"][i] > 0).sum()) for i, e in enumerate(EVENTS)},
            "salience": {e: (tg["imp"][i][tg["imp"][i] > 0] / 255.0).round(3).tolist() for i, e in enumerate(EVENTS)},
            "frame_share": {f: float(tg["act"][i].mean()) for i, f in enumerate(FRAMES)},
            "state": np.bincount(tg["state"], minlength=5).tolist(),
            "tension_share": float((ten > 0.02).mean()), "tension_share_high": float((ten > 0.4).mean()),
            "devices": [{"kind": d["kind"], "bars": round(d["bars"], 2), "amp": round(d["amp"], 3), "shape": d.get("shape", "ramp"),
                         "composer": bool(d.get("composer")), "t0": round(d["t0"], 3), "t1": round(d["t1"], 3)} for d in devs],
            "measured_salience": levels is not None,
            # Share of rising-ramp frames (gradual) that lie inside tension, and of all gradual frames that are falling.
            "reg_mean": {r: float(tg["reg"][i].mean() / 255.0) for i, r in enumerate(REGS)},
        }
        side.write_text(json.dumps(row))
        return row
    except Exception as exc:  # broken track: report, keep going
        return {"track": tid, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mel-cache", default=str(GEN_MEL_CACHE))
    ap.add_argument("--set", default=str(GEN_TRACKS))
    ap.add_argument("--out", default=str(TARGETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="rebuild existing files")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in Path(args.mel_cache).glob("*.npz"))
    jobs = [(t, args.mel_cache, args.set, args.out, args.force) for t in ids]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 4))) as pool:
        rows = list(pool.map(convert, jobs, chunksize=8))
    bad = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    for r in bad:
        print(f"[targets] FAIL {r['track']}: {r['error']}")
    frames = sum(r["frames"] for r in ok)
    minutes = frames / (22050 / 1024) / 60
    stats = {
        "n_tracks": len(ok), "failed": bad, "frames": frames, "minutes": round(minutes, 1),
        "events": {e: sum(r["events"][e] for r in ok) for e in EVENTS},
        "events_per_min": {e: round(sum(r["events"][e] for r in ok) / minutes, 2) for e in EVENTS},
        "salience_median": {e: round(float(np.median(sum((r["salience"][e] for r in ok), []) or [0])), 3) for e in EVENTS},
        "frame_share": {f: round(sum(r["frame_share"][f] * r["frames"] for r in ok) / frames, 4) for f in FRAMES},
        "state_share": (np.sum([r["state"] for r in ok], axis=0) / frames).round(4).tolist(),
        "reg_mean": {k: round(sum(r["reg_mean"][k] * r["frames"] for r in ok) / frames, 4) for k in REGS},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "failed"}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
