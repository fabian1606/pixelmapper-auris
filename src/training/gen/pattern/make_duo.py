"""Packs a behaviour run and a real-music grid run into one DuoNet checkpoint.

Usage (repo root): $PY src/training/gen/pattern/make_duo.py --pattern v4-pattern --grid v4-grid --name v4
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import torch

from gen.pattern.common import RUNS
from gen.pattern.pattern_model import build_pattern_from_config


def main() -> int:
    """Writes runs/<name>/{final.pt, config.json}."""
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("--pattern", "--grid", "--name"):
        ap.add_argument(a, required=True)
    ap.add_argument("--suspense", action="store_true", help="merge the suspense output into Tension")
    ap.add_argument("--tension", help="run whose network supplies Tension alone (small LagNet)")
    args = ap.parse_args()
    p, g = (torch.load(RUNS / n / "final.pt", map_location="cpu", weights_only=False) for n in (args.pattern, args.grid))
    if not (p["config"]["agc"] and g["config"]["agc"]):
        raise SystemExit("both runs must use --agc: DuoNet feeds one input to both networks")
    cfg = {**p["config"]["model"], "arch": "duo", "grid": g["config"]["model"], **({"suspense_mix": True} if args.suspense else {})}
    t = torch.load(RUNS / args.tension / "final.pt", map_location="cpu", weights_only=False) if args.tension else None
    if t:
        cfg["tension"] = t["config"]["model"]
    model = build_pattern_from_config(cfg)
    model.pattern.load_state_dict(p["model"])
    model.grid.load_state_dict(g["model"])
    if t:
        model.tension.load_state_dict(t["model"])
    config = {**p["config"], "model": cfg, "parts": {"pattern": args.pattern, "grid": args.grid, "tension": args.tension},
              "params": sum(x.numel() for x in model.parameters())}
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, out / "final.pt")
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(f"[duo] {out / 'final.pt'}: {config['params']} parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
