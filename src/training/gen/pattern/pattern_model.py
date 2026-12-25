"""Pattern model: the live model's causal two-rate TCN trunk
(src/training/train/model.py, unchanged code, 59.5 s receptive field)
with one output conv of `common.N_OUT` channels. `forward` returns raw logits
(B, N_OUT, T); `probabilities` maps them to 0..1 per head kind (sigmoid for
detectors and regressions, softmax over the five state channels).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gen.pattern.common import N_OUT, SL_STATE

from model import SIZES, SLOW_FACTOR, LiveNet, ModelConfig  # noqa: E402  (train/model.py)

LAG_KEYS = ("lag_channels", "wide", "suspense")  # optional arguments of lag_model.LagNet stored in a run's config


class PatternNet(LiveNet):
    """LiveNet trunk with the pattern head layout of common.CHANNELS."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.head_out = nn.Conv1d(cfg.head_channels, N_OUT, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 80) log1p mel -> (B, N_OUT, T) logits, one-shot from the
        zero state (same computation as `LiveNet.forward` without streaming)."""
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
        return self.head_out(F.elu(self.head_hidden(torch.cat([h, up], dim=1))))


def probabilities(logits: torch.Tensor) -> torch.Tensor:
    """(B, N_OUT, T) logits -> same shape in 0..1 (state channels: softmax)."""
    p = torch.sigmoid(logits)
    p[:, SL_STATE] = torch.softmax(logits[:, SL_STATE], dim=1)
    return p


def build_pattern(size: str = "small", head_channels: int | None = None) -> PatternNet:
    """Model from a size preset of the live model (tiny ~0.1 M, small ~0.3 M parameters)."""
    cfg = ModelConfig(**SIZES[size].to_dict())
    if head_channels:
        cfg.head_channels = head_channels
    return PatternNet(cfg)


def build_pattern_from_config(cfg: dict) -> PatternNet:
    """Model from a stored ModelConfig dict (checkpoints). The optional key `arch`
    selects the v4 networks: "lag" (repetition sensor) or "duo" (lag + own grid network) or "both-ways" (offline teacher); LAG_KEYS size them (v8)."""
    cfg = dict(cfg)
    lag, mix = {k: cfg.pop(k) for k in LAG_KEYS if k in cfg}, cfg.pop("suspense_mix", False)
    ten = cfg.pop("tension", None)
    arch, grid = cfg.pop("arch", "tcn"), cfg.pop("grid", None)
    if arch == "tcn":
        return PatternNet(ModelConfig(**cfg))
    from gen.pattern.lag_model import BothWaysNet, DuoNet, LagNet  # local: lag_model imports this module
    if arch == "both-ways":
        return BothWaysNet(ModelConfig(**cfg), **lag)
    if arch == "lag":
        return LagNet(ModelConfig(**cfg), **lag)
    return DuoNet(ModelConfig(**cfg), ModelConfig(**grid), suspense_mix=mix,
                  tension_cfg=ModelConfig(**{k: v for k, v in ten.items() if k != "arch"}) if ten else None, **lag)


def load_checkpoint(path: str, device: torch.device | str = "cpu") -> tuple[PatternNet, dict]:
    """Loads `final.pt` / `last.pt`-style checkpoints -> (model in eval mode, config)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_pattern_from_config(ck["config"]["model"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["config"]
