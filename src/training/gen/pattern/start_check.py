"""How much Tension before a strong release depends on where playback was started (live path: AGC from the first frame).

30 annotated house / techno songs; every song is started 100, 60, 45, 30 and 20 s before the release. A good model
shows nearly the same Tension each time. v6 on 2026-12-23: peak range median 0.09, max 0.38; the shorter the start, the higher.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/start_check.py --runs v6 v8
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse

import numpy as np
import torch

from gen.pattern.common import CHANNELS, FPS
from gen.pattern.listener_data import annotated
from gen.pattern.live_engine import WINDOW, model_of

import features  # noqa: E402  (train/features.py)

STARTS = (100, 60, 45, 30, 20)  # s before the release
TEN = CHANNELS.index("tension")


@torch.no_grad()
def live_tension(run: str, power: np.ndarray, hop: int = 160) -> np.ndarray:
    """Tension per frame as the live page shows it."""
    mel = np.asarray(features.StreamingAGC().push(power), np.float32)
    net, out = model_of(run)[0], np.zeros(len(mel))
    for pos in range(0, len(mel), hop):
        end = min(pos + hop, len(mel))
        s = max(0, (end - WINDOW + 7) // 8 * 8)
        out[pos:end] = torch.sigmoid(net(torch.from_numpy(mel[s:end])[None])[0, TEN]).numpy()[pos - s :]
    return out


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    picks = []
    for r in annotated().values():
        t = next((e["t"] for e in r["ann"]["events"] if e["type"] == "release" and e.get("size", 0) >= 0.7 and e["t"] > 110), None)
        if t and r["genre"] in ("house", "techno"):
            picks.append((r["path"], t))
    peaks: dict[str, list] = {run: [] for run in args.runs}
    for path, t in picks[:30]:
        x, sr = features.load_mono(path)
        f = int(t * FPS)
        power = np.asarray(features.audio_to_logmel(x, sr, log=False), np.float32)[: f + 22]
        for run in args.runs:
            peaks[run].append([live_tension(run, power[f - int(a * FPS) :])[-int(18 * FPS) - 22 : -11].max() for a in STARTS])
    for run, v in peaks.items():
        p = np.array(v)
        d = np.ptp(p, axis=1)
        print(f"{run}: mean peak {dict(zip(STARTS, p.mean(0).round(3).tolist()))} | range per song: median {np.median(d):.2f}, 80 % {np.quantile(d, .8):.2f}, max {d.max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
