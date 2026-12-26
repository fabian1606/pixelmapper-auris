"""Packs a trained run into the folder that src/pixelmapper_auris loads: config.json + model.safetensors.

Usage (repo root): $PY src/training/export_release.py --run v9.1 --out model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from safetensors.torch import save_file

from gen.pattern.common import CHANNELS, RUNS, SL_STATE
from gen.pattern.decode import FALL

PUBLIC = {"boundary": "section", "deviation": "fill"}  # names outside the training code
EVENTS = ("switch", "deviation", "enter", "leave", "release", "boundary")


def public(name: str) -> str:
    """Channel name in the released model."""
    head, _, tail = name.rpartition(".")
    tail = PUBLIC.get(tail, tail)
    return f"size.{tail}" if head == "sal" else f"{head}.{tail}" if head else tail


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="v9.1")
    ap.add_argument("--out", default="model")
    args = ap.parse_args()
    ck = torch.load(RUNS / args.run / "final.pt", map_location="cpu", weights_only=False)
    c = ck["config"]["model"]
    keys = ("stem_channels", "fast_channels", "fast_dilations", "slow_channels", "slow_dilations", "head_channels", "kernel")
    thr = json.loads((RUNS / args.run / "thresholds_real.json").read_text())
    config = {"name": args.run, "sample_rate": 22050, "hop": 1024, "mel_bands": 80, "channels": [public(n) for n in CHANNELS],
              "state_channels": [SL_STATE.start, SL_STATE.stop], "thresholds": {public(e): thr[e] for e in EVENTS}, "fall": FALL,
              "gap": {"section": 2.0}, "pattern": {k: c[k] for k in (*keys, "lag_channels", "wide")}, "grid": {k: c["grid"][k] for k in keys}}
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    weights = {k: v.contiguous() for k, v in ck["model"].items() if not k.endswith("num_batches_tracked")}
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt", "run": args.run})
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    n = sum(v.numel() for k, v in weights.items() if "running_" not in k)
    print(f"[export] {args.run} -> {out}: {n} parameters, {(out / 'model.safetensors').stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
