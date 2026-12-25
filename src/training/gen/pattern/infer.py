"""Run a trained pattern model over real tracks (real/mel/) and generated test
tracks, and store the per-frame probabilities compactly:
real/pred/<run>/<id>.npz with `prob` uint8 (C, T) (= probability * 255,
channel order common.CHANNELS) and `fps`. Generated test tracks go to
real/pred/<run>/<set>/ (the same track id is different audio in v1 and v3).

Runs trained with --agc get every input through the live model's level
normalisation (agc.py). The fixed gain stored in real/mel/ is then irrelevant:
the AGC cancels it (test_agc.py), so quiet recordings need no hand gain.

Usage (repo root):
    $PY src/training/gen/pattern/infer.py --name mix-b [--gen-test]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from gen.pattern.common import CHANNELS, FPS, GEN_MEL_CACHE, REAL, RUNS, SET
from gen.pattern.pattern_data import iter_full_tracks
from gen.pattern.pattern_model import load_checkpoint, probabilities
from gen.pattern.real_tracks import select_tracks
from gen.probe.train_probe import pick_device


def pred_path(run: str, tid: str) -> Path:
    """Prediction file of a track: real tracks lie directly in the run folder,
    generated ones under the active set (`<run>/<set>/`)."""
    direct = REAL / "pred" / run / f"{tid}.npz"
    return direct if direct.exists() else REAL / "pred" / run / SET / f"{tid}.npz"


def load_pred(run: str, tid: str) -> np.ndarray:
    """Stored probabilities of one track as float32 (C, T) in 0..1."""
    with np.load(pred_path(run, tid)) as z:
        return z["prob"].astype(np.float32) / 255.0


@torch.no_grad()
def run_model(model: torch.nn.Module, items: list[tuple[str, Path]], out_dir: Path, device: torch.device, agc: bool = False) -> int:
    """Predicts every (id, mel npz) not yet in out_dir. Returns the number written."""
    todo = [(tid, p) for tid, p in items if not (out_dir / f"{tid}.npz").exists()]
    tracks = []
    for tid, p in todo:
        with np.load(p) as z:
            mel = np.asarray(z["mel"], np.float16)
        tracks.append(SimpleNamespace(name=tid, mel=mel, length=int(mel.shape[0])))
    out_dir.mkdir(parents=True, exist_ok=True)
    for group, mel in iter_full_tracks(tracks, device, batch_size=4, agc=agc):
        p = probabilities(model(mel)).float().cpu().numpy()
        for b, tr in enumerate(group):
            q = np.round(p[b, :, : tr.length] * 255).astype(np.uint8)
            tmp = out_dir / f"{tr.name}.tmp.npz"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, prob=q, fps=np.float64(FPS), channels=np.array(CHANNELS))
            os.replace(tmp, out_dir / f"{tr.name}.npz")
    return len(todo)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name")
    ap.add_argument("--gen-test", action="store_true", help="also the generated test split")
    ap.add_argument("--gen-val", action="store_true", help="also the generated val split (development data for cue policies)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--partial", action="store_true",
                    help="use last.pt of a run that is still training (predictions go to pred/<name>-preview)")
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    agc = bool(json.loads((RUNS / args.name / "config.json").read_text()).get("agc", False))
    if args.partial:
        from gen.pattern.pattern_model import build_pattern_from_config
        cfg = json.loads((RUNS / args.name / "config.json").read_text())
        model = build_pattern_from_config(cfg["model"])
        model.load_state_dict(torch.load(RUNS / args.name / "last.pt", map_location="cpu", weights_only=False)["model"])
        model.to(device).eval()
    else:
        model, _ = load_checkpoint(str(RUNS / args.name / "final.pt"), device)
    out = REAL / "pred" / (args.name + ("-preview" if args.partial else ""))
    # Tracks whose mel exists (real_tracks.py may still be running: it writes tracks.json at the end).
    listed = json.loads((REAL / "tracks.json").read_text()) if (REAL / "tracks.json").exists() else select_tracks()
    items = [(t["id"], REAL / "mel" / f"{t['id']}.npz") for t in listed if (REAL / "mel" / f"{t['id']}.npz").exists()]
    n = run_model(model, items, out, device, agc)
    if args.gen_test:
        names = json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"]
        n += run_model(model, [(x, GEN_MEL_CACHE / f"{x}.npz") for x in names], out / SET, device, agc)
        items += names
    if args.gen_val:
        names = json.loads((GEN_MEL_CACHE / "splits.json").read_text())["val"]
        n += run_model(model, [(x, GEN_MEL_CACHE / f"{x}.npz") for x in names], out / SET, device, agc)
        items += names
    print(f"[infer] {args.name}: {n} new predictions -> {out} ({len(items)} tracks, agc {agc}, generated set {SET})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
