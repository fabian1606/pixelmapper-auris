"""model/ -> model/app/auris.bin: the weights as the app reads them, and auris-parity.bin for its test.

    python src/app/export_weights.py

The app (https://github.com/fabian1606/pixelmapper, rs-engine/autopilot/src/auris/weights.rs) fetches both from here. It reads the tensors in exactly the order written here. Batch norms are folded
into the convolution before them; everything is stored as float16, little endian. Matrices are written column by column (all outputs
of the first input, then of the second ...), the order the Rust code multiplies in.

Test data (auris-parity.bin): a pseudo-random mel sequence is generated on both sides by the same formula, the file holds the
outputs of the PyTorch model for some of its frames.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "model" / "app"
MAGIC = b"AURIS\x01\x00\x00"
FRAMES = 1500  # 70 s: more than the 59.5 s the network sees


class Writer:
    """Collects tensors in reading order."""

    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []

    def put(self, a: np.ndarray) -> None:
        self.parts.append(np.asarray(a, np.float32).ravel())

    def matrix(self, w: np.ndarray) -> None:
        """(outputs, inputs) column by column."""
        self.put(w.T)

    def bytes(self) -> bytes:
        flat = np.concatenate(self.parts)
        assert np.abs(flat).max() < 60000
        return MAGIC + struct.pack("<I", len(flat)) + flat.astype("<f2").tobytes()


def fold(sd: dict, conv: str, norm: str) -> tuple[np.ndarray, np.ndarray]:
    """Convolution weights and bias with the batch norm behind it multiplied in."""
    s = sd[f"{norm}.weight"] / np.sqrt(sd[f"{norm}.running_var"] + 1e-5)
    w = sd[f"{conv}.weight"] * s[:, None, None]
    return w, (sd[f"{conv}.bias"] - sd[f"{norm}.running_mean"]) * s + sd[f"{norm}.bias"]


def trunk(out: Writer, sd: dict, p: str, fast: int, slow: int) -> None:
    """Stem, fast layers, slow layers (GridNet.trunks)."""
    s = sd[f"{p}stem.in_norm.weight"] / np.sqrt(sd[f"{p}stem.in_norm.running_var"] + 1e-5)
    out.put(s)
    out.put(sd[f"{p}stem.in_norm.bias"] - sd[f"{p}stem.in_norm.running_mean"] * s)
    for c in ("c1", "c2"):
        out.put(sd[f"{p}stem.{c}.conv.weight"])  # (out, in, frequency, time)
        out.put(sd[f"{p}stem.{c}.conv.bias"])
    dense(out, sd, f"{p}stem.proj")
    for i in range(fast):
        residual(out, sd, f"{p}fast.{i}.")
    dense(out, sd, f"{p}slow_in")
    for i in range(slow):
        residual(out, sd, f"{p}slow.{i}.")


def residual(out: Writer, sd: dict, p: str) -> None:
    """One dilated layer: three taps (oldest first), bias, 1x1 mix."""
    w, b = fold(sd, f"{p}conv.conv", f"{p}norm")
    for k in range(w.shape[2]):
        out.matrix(w[:, :, k])
    out.put(b)
    dense(out, sd, f"{p}mix")


def dense(out: Writer, sd: dict, name: str, rows: slice = slice(None)) -> None:
    """1x1 convolution."""
    out.matrix(sd[f"{name}.weight"][rows, :, 0])
    out.put(sd[f"{name}.bias"][rows])


def pseudo_mel(frames: int) -> np.ndarray:
    """The test input of both sides (rs-engine/autopilot/tests/auris_parity.rs): levels 0..5, repeating with changes."""
    t, b = np.arange(frames)[:, None], np.arange(80)[None]
    v = ((t % 43) * 7 + b * 13 + (t // 300) * b * 5) % 97
    return (v / 97 * 4 + (t % 11 == 0) * 1.0).astype(np.float32)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT / "src"))
    from pixelmapper_auris import Auris

    model = Auris.load(ROOT / "model")
    sd = {k: v.numpy().astype(np.float64) for k, v in model.net.state_dict().items()}
    c, out, n = model.config, Writer(), len(model.channels)
    trunk(out, sd, "grid.", len(c["grid"]["fast_dilations"]), len(c["grid"]["slow_dilations"]))
    dense(out, sd, "grid.head_hidden")
    dense(out, sd, "grid.head_out", slice(0, 3))
    trunk(out, sd, "pattern.", len(c["pattern"]["fast_dilations"]), len(c["pattern"]["slow_dilations"]))
    for i in (0, 2):
        out.put(sd[f"pattern.lag_conv.{i}.weight"][:, :, 0])  # (out, in, lag)
        out.put(sd[f"pattern.lag_conv.{i}.bias"])
    dense(out, sd, "pattern.lag_in")
    dense(out, sd, "pattern.lag_to_slow")
    dense(out, sd, "pattern.head_hidden")
    dense(out, sd, "pattern.head_out", slice(3, n))
    dense(out, sd, "pattern.extra_hidden")
    dense(out, sd, "pattern.extra_out", slice(3, n))
    (OUT / "auris.bin").write_bytes(out.bytes())
    print("auris.bin", (OUT / "auris.bin").stat().st_size, "bytes")

    p = model.probabilities(pseudo_mel(FRAMES)).T.astype("<f4")  # (frames, channels)
    keep = np.r_[0:40, 40:FRAMES:9]
    (OUT / "auris-parity.bin").write_bytes(struct.pack("<II", len(keep), n) + keep.astype("<u4").tobytes() + p[keep].tobytes())
    print("auris-parity.bin", len(keep), "frames; tension", p[:, model.channels.index("tension")].min(), p[:, model.channels.index("tension")].max())


if __name__ == "__main__":
    main()
