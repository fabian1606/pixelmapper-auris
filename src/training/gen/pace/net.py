"""The pace network: the two-speed causal network of the model (GridNet) on the fine spectrum, 11.7 s of memory."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gen.pace.features import BANDS
from pixelmapper_auris.network import BLOCK, Residual, Stem, hold

OUTPUTS = ("hit", "pulse", "level", "faster", "slower")
LEVEL_RANGE = (-1.5, 4.5)  # log2 of hits per second
CONFIG = {"stem_channels": 8, "fast_channels": 72, "slow_channels": 104, "head_channels": 72, "kernel": 3,
          "fast_dilations": [1, 2, 4, 8, 16, 32, 64], "slow_dilations": [1, 2, 4, 8, 16, 32], "bands": BANDS}


class PaceNet(nn.Module):
    """(B, T, 48) -> (B, 5, T): logits of hit, pulse, level (0..1 of LEVEL_RANGE), faster, slower."""

    def __init__(self, c: dict = CONFIG, dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = Stem(c["stem_channels"], c["fast_channels"], c["bands"])
        self.fast = nn.ModuleList(Residual(c["fast_channels"], c["kernel"], d) for d in c["fast_dilations"])
        self.slow_in = nn.Conv1d(c["fast_channels"], c["slow_channels"], 1)
        self.slow = nn.ModuleList(Residual(c["slow_channels"], c["kernel"], d) for d in c["slow_dilations"])
        self.head_hidden = nn.Conv1d(c["fast_channels"] + c["slow_channels"], c["head_channels"], 1)
        self.head_out = nn.Conv1d(c["head_channels"], len(OUTPUTS), 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        for layer in self.fast:
            h = layer(h)
        n = h.shape[2] // BLOCK
        s = F.elu(self.slow_in(h[:, :, : n * BLOCK].reshape(*h.shape[:2], n, BLOCK).mean(3)))
        for layer in self.slow:
            s = layer(s)
        return self.head_out(self.dropout(F.elu(self.head_hidden(torch.cat([h, hold(s, h.shape[2])], 1)))))


def level_of(z: torch.Tensor) -> torch.Tensor:
    """Logit -> log2 of hits per second."""
    return torch.sigmoid(z) * (LEVEL_RANGE[1] - LEVEL_RANGE[0]) + LEVEL_RANGE[0]
