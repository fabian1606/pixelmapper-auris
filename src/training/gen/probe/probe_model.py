"""Probe model: the live model's causal two-rate TCN ("tiny" preset of
src/training/train/model.py) with only three heads: beat, downbeat and
boundary logits. State / tension / energy / bars_to_drop are dropped because
the generator and Harmonix define them differently.

The trunk (stem, fast TCN, slow TCN, sample-and-hold upsampling) is the
unchanged `LiveNet` code; only the final 1x1 conv and the head split
differ, so receptive field and causality are identical to the live model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gen.probe.common import HEADS  # also puts train/ on sys.path

from model import SIZES, SLOW_FACTOR, LiveNet, ModelConfig  # noqa: E402  (train/model.py)

# ── Model ────────────────────────────────────────────────────────────────────


class ProbeNet(LiveNet):
    """LiveNet with a 3-channel head (beat, downbeat, boundary logits)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        # Replace the 11-channel output conv of the live model.
        self.head_out = nn.Conv1d(cfg.head_channels, len(HEADS), 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: (B, T, 80) log1p mel -> {head: (B, T) logits}. One-shot from the
        zero state (same as `LiveNet.forward(x)` without streaming)."""
        b, t, _ = x.shape
        h = self.stem(x.transpose(1, 2), None, None)
        for blk in self.fast:
            h = blk(h, None, None)
        # Slow trunk over completed 8-frame blocks.
        s = self.pool(h, None, None)
        if s.shape[2] > 0:
            s = F.elu(self.slow_in(s))
            for blk in self.slow:
                s = blk(s, None, None)
        else:
            s = s.new_zeros(b, self.cfg.slow_channels, 0)
        # Sample-and-hold: frame t sees slow block (t + 1) // 8 - 1 (zeros before).
        seq = torch.cat([s.new_zeros(b, s.shape[1], 1), s], dim=2)
        idx = (torch.arange(t, device=x.device) + 1) // SLOW_FACTOR
        up = seq.index_select(2, idx)
        z = self.head_out(F.elu(self.head_hidden(torch.cat([h, up], dim=1))))
        return {name: z[:, i, :] for i, name in enumerate(HEADS)}


def build_probe(size: str = "tiny") -> ProbeNet:
    """Probe from a size preset of the live model (default tiny, ~98 k params)."""
    return ProbeNet(ModelConfig(**SIZES[size].to_dict()))


def build_probe_from_config(cfg: dict) -> ProbeNet:
    """Probe from a stored ModelConfig dict (checkpoints)."""
    return ProbeNet(ModelConfig(**cfg))
