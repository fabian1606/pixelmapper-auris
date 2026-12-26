"""Parameters and computing time (paper, section 7.5): networks on one CPU core, a three-minute song at once, best of three; then the
whole Python package on real-length noise, step by step, and one live update (74 s of context) on one and four threads.

Usage (repo root): PATTERN_SET=v4 $PY src/training/bench/speed.py [--live <clone of beat_this_live> --checkpoints <folder>]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "training")]

import numpy as np
import torch

from pixelmapper_auris import Auris
from pixelmapper_auris.analyzer import WINDOW, Reader
from pixelmapper_auris.features import FPS, AutoGain, MelStream

SECONDS = 180


@torch.no_grad()
def measure(net: torch.nn.Module, x: torch.Tensor) -> dict:
    """Parameters (millions) and milliseconds per second of audio."""
    net(x[:, :400])
    best = 1e9
    for _ in range(3):
        t = time.time()
        net(x)
        best = min(best, time.time() - t)
    return {"parameters_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "ms_per_second": round(best / SECONDS * 1000, 2)}


def package(model: Auris) -> dict:
    """Milliseconds per second of audio for every step of `Auris.analyze`, one thread."""
    audio = np.random.default_rng(0).normal(size=SECONDS * 44100) * 0.1
    t0 = time.time()
    mel = MelStream(44100)
    x = AutoGain().push(np.concatenate([mel.push(audio), mel.flush()]))
    t1 = time.time()
    p = model.probabilities(x)
    t2 = time.time()
    Reader(model).push(p)
    t3 = time.time()
    return {k: round(v / SECONDS * 1000, 1) for k, v in (("features", t1 - t0), ("networks", t2 - t1), ("events and bars", t3 - t2), ("total", t3 - t0))}


def update(model: Auris, threads: int) -> float:
    """Milliseconds of the networks for one live update."""
    torch.set_num_threads(threads)
    x, best = np.random.default_rng(0).random((WINDOW, 80), np.float32) * 4, 1e9
    for _ in range(6):
        t = time.time()
        model.probabilities(x)
        best = min(best, time.time() - t)
    return round(best * 1000)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", type=Path)
    ap.add_argument("--checkpoints", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    x = torch.rand(1, int(SECONDS * FPS) // 8 * 8, 80) * 4
    model = Auris.load(ROOT / "model")
    net = model.net
    res = {"v9.1": measure(net, x), "pattern": measure(net.pattern, x), "grid": measure(net.grid, x)}
    res["package_ms_per_second"] = package(model)
    if args.live:
        from bench.beat import causal_attention

        sys.path.insert(0, str(args.live))
        import beat_this.model.roformer as attention
        from beat_this.inference import load_model

        attention.Attend.forward = causal_attention(attention.Attend.forward)
        for name in ("beat_this_live", "beat_this_live_large"):
            res[name] = measure(load_model(str(args.checkpoints / f"{name}.ckpt"), "cpu"), torch.rand(1, SECONDS * 50, 128) * 4)
    res["live_update_ms"] = {f"{n} threads": update(model, n) for n in (1, 4)}
    (ROOT / "results" / "speed.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
