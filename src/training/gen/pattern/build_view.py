"""Build the data and the page of the pattern viewer.

Tracks: the user's recordings, the viewer subset of the FMA tracks, FMA
tracks with analyzer labels (real/tracks.json, `view`), and one generated
test track per genre with its truth. Per track, in
data/gen/pattern/view/data/:

    <id>.json   meta, audio URL, reference lanes (light marks, analyzer events, truth sections)
    <run>/<id>.bin   per model run: uint8 rows of T frames: row 0 = loudness overview, then the
                model's probabilities * 255 in common.CHANNELS order (the page decodes events
                itself, so thresholds can be changed in the browser)
    <id>.truth.bin   generated tracks: uint8 rows (TRUTH_ROWS) of the targets
    index.json  track list, channel names, the runs with their default thresholds
Several runs can be built side by side (`--runs`); the page has a run selector,
and every judgement records the run and threshold it was made on.
The page itself (viewer/index.html, style.css, src/*.ts) is bundled with
`bun build` into view/app.js and copied next to the data.

Usage (repo root):
    $PY src/training/gen/pattern/build_view.py --runs v3-mix gen-a mix-b [--no-bundle]   # first = shown at start
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from gen.pattern.common import (CHANNELS, EARLY_S, EVENTS, FPS, FRAMES, GEN_MEL_CACHE, GEN_TRACKS, LATE_S, REAL, REGS, RUNS,
                                SAMPLES, TARGETS, VIEW)
from gen.pattern.decode import MIN_DIST_S
from gen.pattern.infer import pred_path
from gen.pattern.real_tracks import GENRES, select_tracks

HERE = Path(__file__).resolve().parent
TRUTH_ROWS = tuple(f"ev.{e}" for e in EVENTS) + FRAMES + ("state",) + REGS
# Analyzer event type -> viewer event type.
ANALYZER_MAP = {"pattern_switch": "switch", "deviation": "deviation", "layer_enter": "enter", "layer_leave": "leave",
                "drop": "release", "section": "boundary", "buildup_start": "buildup_start"}
MARK_TAGS_SWITCH = ("t1", "t2")
# Names of the runs in the page's selector.
RUN_LABELS = {"v9.1": "v9.1 — v9 with the new beat network", "v9": "v9 — learned from the whole-song teacher t1", "v8": "v8 — larger network", "v8-suspense": "v8-suspense — v8, Tension also rises when the music holds back",
              "v7.1": "v7.1 — v7 with the Tension of v6",
              "gen-a": "gen-a — first version (generated music only)", "mix-b": "mix-b — first version + real music for the beat",
              "v3-mix-long": "v3-mix-long — new: quiet / phone-mic robust, new Tension material"}
DEFAULT_THR = {**{e: 0.5 for e in EVENTS}, "boundary": 0.4, "fade": 0.5, "beat": 0.5, "downbeat": 0.5}


def overview(mel: np.ndarray) -> np.ndarray:
    """Loudness overview per frame 0..255 from the log-mel (no audio decoding needed)."""
    lv = mel.astype(np.float32).mean(axis=1)
    top = float(np.percentile(lv, 99.5)) or 1.0
    return np.round(np.clip(lv / top, 0, 1) * 255).astype(np.uint8)


def marks_of(tid: str) -> list[dict]:
    """The user's light marks of a recording: [{t, tag, label, color, switch}]."""
    path = SAMPLES / "tracker" / "marks" / f"{tid}.json"
    if not path.exists():
        return []
    m = json.loads(path.read_text())
    tags = {t["id"]: t for t in m.get("tags", [])}
    return sorted(({"t": round(k["t"], 2), "tag": k["tag"], "label": tags.get(k["tag"], {}).get("label", k["tag"]),
                    "color": tags.get(k["tag"], {}).get("color", "#888"), "switch": k["tag"] in MARK_TAGS_SWITCH}
                   for k in m.get("marks", []) if k.get("t") is not None), key=lambda x: x["t"])


def analyzer_of(tid: str, min_conf: float = 0.5) -> dict | None:
    """Offline-analyzer events mapped onto the viewer's types: {type: [[t, n_layers]]}
    (events of one type within 0.3 s are one entry with a count)."""
    for folder in ("labels", "labels_fma"):
        path = SAMPLES / "analyze" / folder / f"{tid}.json"
        if path.exists():
            break
    else:
        return None
    lab = json.loads(path.read_text())
    out: dict[str, list[list[float]]] = {}
    for e in sorted(lab.get("events", []), key=lambda e: e["t"]):
        typ = ANALYZER_MAP.get(e.get("type"))
        if typ is None or e.get("conf", 1.0) < min_conf:
            continue
        rows = out.setdefault(typ, [])
        if rows and e["t"] - rows[-1][0] <= 0.3:
            rows[-1][1] += 1
        else:
            rows.append([round(float(e["t"]), 2), 1])
    return out


def write_bin(path: Path, rows: np.ndarray) -> None:
    """uint8 (R, T) -> raw bytes, atomically."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(np.ascontiguousarray(rows, np.uint8).tobytes())
    os.replace(tmp, path)


def build_track(t: dict, runs: list[str], data: Path) -> dict | None:
    """One track -> data files for every run. Returns its index entry (None without any prediction)."""
    mel_path = (GEN_MEL_CACHE if t["group"] == "gen" else REAL / "mel") / f"{t['id']}.npz"
    have = [r for r in runs if pred_path(r, t["id"]).exists()]
    if not have or not mel_path.exists():
        return None
    with np.load(mel_path) as z:
        level = overview(z["mel"])
    n = int(level.shape[0])
    for run in have:
        with np.load(pred_path(run, t["id"])) as z:
            prob = z["prob"]
        n = min(n, prob.shape[1])
        (data / run).mkdir(parents=True, exist_ok=True)
        write_bin(data / run / f"{t['id']}.bin", np.concatenate([level[None, :n], prob[:, :n]], axis=0))
    meta = {"id": t["id"], "title": t.get("title", t["id"]), "group": t["group"], "genre": t.get("genre", ""),
            "frames": n, "fps": FPS, "dur": round(n / FPS, 2), "audio": "/" + t["audio"], "runs": have,
            "marks": marks_of(t["id"]), "analyzer": analyzer_of(t["id"]), "truth": None, "sections": None}
    if t["group"] == "gen":
        with np.load(TARGETS / f"{t['id']}.npz") as z:
            truth = np.concatenate([z["imp"], z["act"] * 255, z["state"][None], z["reg"]], axis=0)[:, :n]
        write_bin(data / f"{t['id']}.truth.bin", truth)
        lab = json.loads((GEN_TRACKS / t["id"] / "labels.json").read_text())
        meta["truth"] = list(TRUTH_ROWS)
        meta["sections"] = [[round(s["t_start"], 2), round(s["t_end"], 2), s["kind"]] for s in lab["sections"]]
    (data / f"{t['id']}.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    return {k: meta[k] for k in ("id", "title", "group", "genre", "dur")} | {
        "nMarks": len(meta["marks"]), "hasAnalyzer": meta["analyzer"] is not None}


def run_entry(run: str) -> dict:
    """Index entry of a run: name, label for the selector, default thresholds and where they come from."""
    thr = dict(DEFAULT_THR)
    run_dir = RUNS / run
    # Defaults: rate-matched thresholds for real music (calibrate_real.py) when present, else the generated-tuned ones.
    tp = next((p for p in (run_dir / "thresholds_real.json", run_dir / "thresholds.json") if p.exists()), None)
    if tp:
        thr.update(json.loads(tp.read_text()))
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    return {"name": run, "label": RUN_LABELS.get(run, run), "thresholds": thr, "thresholdsSource": tp.name if tp else None,
            "agc": bool(cfg.get("agc")), "set": cfg.get("set", "v1")}


def gen_picks() -> list[dict]:
    """One generated test track per genre (first by name) as reference with truth."""
    test = sorted(json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"])
    out = []
    for g in GENRES:
        ids = [n for n in test if n.startswith(g + "_")]
        if ids:
            out.append({"id": ids[0], "group": "gen", "genre": g, "audio": f"gen/tracks/{ids[0]}/mix.flac", "title": ids[0]})
    return out


def bundle() -> None:
    """Bundles viewer/src/app.ts with bun and copies the static files into the view folder."""
    VIEW.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "review.html", "live.html", "style.css"):
        shutil.copyfile(HERE / "viewer" / name, VIEW / name)
    for src, out in (("app.ts", "app.js"), ("review.ts", "review.js"), ("live_page.ts", "live.js")):
        subprocess.run(["bun", "build", str(HERE / "viewer" / "src" / src), "--outfile", str(VIEW / out),
                        "--target", "browser"], check=True, capture_output=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[], help="prediction sets (real/pred/<run>/); the first is shown at start")
    ap.add_argument("--no-bundle", action="store_true", help="only rebuild the data")
    ap.add_argument("--bundle-only", action="store_true", help="only rebuild the page (app.js, review.js, html, css)")
    args = ap.parse_args(argv)
    if args.bundle_only:
        bundle()
        return 0
    data = VIEW / "data"
    data.mkdir(parents=True, exist_ok=True)
    listed = json.loads((REAL / "tracks.json").read_text()) if (REAL / "tracks.json").exists() else select_tracks()
    tracks = [t for t in listed if t.get("view")] + gen_picks()
    entries = [e for e in (build_track(t, args.runs, data) for t in tracks) if e]
    index = {"built": time.strftime("%Y-%m-%d %H:%M"), "model": args.runs[0], "runs": [run_entry(r) for r in args.runs],
             "channels": ["level", *CHANNELS], "fps": FPS, "minDistS": MIN_DIST_S, "earlyS": EARLY_S, "lateS": LATE_S,
             "tracks": entries}
    tmp = data / "index.json.tmp"
    tmp.write_text(json.dumps(index, ensure_ascii=False, indent=1))
    os.replace(tmp, data / "index.json")
    if not args.no_bundle:
        bundle()
    print(f"[view] {len(entries)}/{len(tracks)} tracks, runs {args.runs} -> {VIEW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
