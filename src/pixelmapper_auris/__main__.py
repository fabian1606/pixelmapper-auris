"""Command line: python -m pixelmapper_auris song.wav [--model model] [--json out.json]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analyzer import Auris


def main() -> int:
    """Analyses one file and prints the changes, or writes everything as JSON."""
    ap = argparse.ArgumentParser(prog="pixelmapper_auris", description="Tension, changes, beat and bar of a song.")
    ap.add_argument("audio")
    ap.add_argument("--model", default="model", help="folder with config.json and model.safetensors")
    ap.add_argument("--json", metavar="FILE", help="write curves, events and beats")
    args = ap.parse_args()
    r = Auris.load(args.model).analyze(args.audio)
    if args.json:
        Path(args.json).write_text(json.dumps(r.to_dict()))
        return 0
    bars = [b for b in r.beats if b.in_bar == 1]
    print(f"{len(r.curves['tension']) / r.fps:.0f} s, {len(r.beats)} beats, {len(bars)} bars")
    for e in r.events:
        now = r.curves["tension"][min(int(e.time * r.fps), len(r.curves["tension"]) - 1)]
        print(f"{int(e.time // 60)}:{e.time % 60:04.1f}  {e.type:8s} {e.probability:.2f}  tension {now:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
