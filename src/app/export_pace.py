"""A run of the pace network -> model/pace.safetensors + pace.json, and model/app/pace.bin + pace-parity.bin for the app.

    python src/app/export_pace.py --run data/gen/pace/runs/p3/best.pt

Same format and tensor order as export_weights.py; the network is src/training/gen/pace/net.py. The parity file holds test data without audio: a pseudo-random input made by the same formula on both sides, and the outputs for some frames.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_weights import OUT, ROOT, Writer, dense, trunk  # noqa: E402

FRAMES = 2400


def pseudo_input(frames: int, bands: int) -> np.ndarray:
    """The test input of both sides (rs-engine/autopilot/tests/auris_parity.rs)."""
    t, b = np.arange(frames)[:, None], np.arange(bands)[None]
    v = ((t % 41) * 5 + b * 11 + (t // 500) * b * 3) % 89
    return (v / 89 * 5 + (t % 13 == 0) * 2.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "training")]
    import torch
    from safetensors.torch import save_file
    from gen.pace.net import LEVEL_RANGE, OUTPUTS, PaceNet

    ck = torch.load(args.run, map_location="cpu", weights_only=False)
    c, net = ck["config"]["model"], PaceNet(ck["config"]["model"]).eval()
    net.load_state_dict(ck["model"])
    weights = {k: v.contiguous() for k, v in ck["model"].items() if not k.endswith("num_batches_tracked")}
    save_file(weights, str(ROOT / "model" / "pace.safetensors"), metadata={"format": "pt", "run": args.run.parent.name})
    info = {"name": args.run.parent.name, "sample_rate": 22050, "window": 1024, "hop": 256, "outputs": OUTPUTS, "level_range": LEVEL_RANGE, "network": c}
    (ROOT / "model" / "pace.json").write_text(json.dumps(info, indent=1) + "\n")
    sd, out = {k: v.numpy().astype(np.float64) for k, v in net.state_dict().items()}, Writer()
    trunk(out, sd, "", len(c["fast_dilations"]), len(c["slow_dilations"]))
    dense(out, sd, "head_hidden")
    dense(out, sd, "head_out")
    (OUT / "pace.bin").write_bytes(out.bytes())
    print("pace.bin", (OUT / "pace.bin").stat().st_size, "bytes")

    with torch.no_grad():
        p = torch.sigmoid(net(torch.from_numpy(pseudo_input(FRAMES, c["bands"]))[None]))[0].T.numpy().astype("<f4").copy()
    p[:, 2] = LEVEL_RANGE[0] + p[:, 2] * (LEVEL_RANGE[1] - LEVEL_RANGE[0])
    keep = np.r_[0:40, 40:FRAMES:17]
    (OUT / "pace-parity.bin").write_bytes(struct.pack("<II", len(keep), p.shape[1]) + keep.astype("<u4").tobytes() + p[keep].tobytes())


if __name__ == "__main__":
    main()
