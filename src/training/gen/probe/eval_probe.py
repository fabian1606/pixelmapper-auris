"""Evaluate probe runs on the Harmonix test split (real, human labels) and,
optionally, on the test split of a generated set (in-domain).

Writes runs/<name>/eval_<target>.json with per-track counts
(tp / n_ref / n_est per metric) and the summary (mean per-track F with a 95 %
bootstrap CI over tracks, and the pooled F of train/metrics.py). Existing
eval files are skipped unless --force.

Usage (repo root):
    $PY src/training/gen/probe/eval_probe.py --runs real-100 real-010
    $PY src/training/gen/probe/eval_probe.py --all --gen-set data/gen/probe/cache/tracks
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import math
from pathlib import Path

import torch

from gen.probe.common import HARMONIX_CACHE, RUNS
from gen.probe.probe_data import load_set
from gen.probe.probe_eval_core import evaluate_tracks
from gen.probe.probe_model import build_probe_from_config
from gen.probe.train_probe import pick_device


def _clean(obj):
    """NaN -> None for strict JSON."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run names under the runs dir")
    ap.add_argument("--all", action="store_true", help="every run with a final.pt")
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--harmonix", default=str(HARMONIX_CACHE))
    ap.add_argument("--gen-set", nargs="*", default=[], help="converted generated cache dirs (in-domain test)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    names = sorted(p.parent.name for p in runs_dir.glob("*/final.pt")) if args.all else args.runs
    device = pick_device(args.device)
    # Test sets: Harmonix test split + each generated set's test split.
    targets = {}
    tracks, splits = load_set(args.harmonix)
    targets["harmonix"] = [tracks[n] for n in splits["test"]]
    for g in args.gen_set:
        gt, gs = load_set(g)
        targets[f"gen-{Path(g).name}"] = [gt[n] for n in gs["test"]]
    for name in names:
        ck_path = runs_dir / name / "final.pt"
        if not ck_path.exists():
            print(f"[eval] {name}: no final.pt, skipped")
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = build_probe_from_config(ck["config"]["model"])
        model.load_state_dict(ck["model"])
        model.to(device)
        for tag, tr in targets.items():
            out = runs_dir / name / f"eval_{tag}.json"
            if out.exists() and not args.force:
                continue
            res = evaluate_tracks(model, tr, device)
            out.write_text(json.dumps(_clean(res), indent=1))
            s = res["summary"]
            print(f"[eval] {name} on {tag} ({s['n_tracks']} tracks): " + " ".join(
                f"{m} {s[m]['mean']:.3f} [{s[m]['ci_lo']:.3f},{s[m]['ci_hi']:.3f}]"
                for m in s if m != "n_tracks"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
