"""Causal live model.

Architecture (all ops: Conv1d/Conv2d, BatchNorm (foldable), ELU, MaxPool2d over
frequency, mean pooling over time, gather; no recurrence):

    log-mel (B, T, 80)
      -> input BatchNorm over bands
      -> 2D stem: 2 x [causal Conv2d (freq 3 x time 3), ELU, MaxPool freq /2]
      -> concat(stem features, raw bands) -> 1x1 Conv1d -> C channels
      -> FAST trunk (frame rate): residual causal dilated TCN, k=3, d=1..64
      -> SLOW trunk: causal block mean x8 (pooled frame k = frames 8k..8k+7)
           -> residual causal dilated TCN at 1/8 rate, k=3, d=1..32
           -> "sample and hold" upsampling: frame t sees the newest *completed*
              slow block, i.e. block (t + 1) // 8 - 1 (zeros before the first)
      -> heads: concat(fast, slow) -> 1x1 conv -> ELU -> 1x1 conv -> 11 channels

Every layer runs through one code path with an explicit streaming state
(left context buffers, pooling remainder, last slow output, frame counter).
`forward(x)` starts from the zero state (= silence history since log1p(0) = 0),
`forward(x, state)` continues a stream. Chunked streaming is therefore exactly
equal to one-shot inference (verified in test_model.py) and the Rust side can
reimplement the same buffers 1:1 (or use tract's pulse transform).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Constants ────────────────────────────────────────────────────────────────

N_MELS = 80  # mel bands of the input
N_STATES = 5  # groove, breakdown, buildup, drop, silence
STATE_NAMES = ["groove", "breakdown", "buildup", "drop", "silence"]
BARS_CAP = 16.0  # bars_to_drop is capped at 16 bars in the cache
SLOW_FACTOR = 8  # frame-rate ratio between the fast and the slow trunk

# Output channel layout of the head (order of the final 1x1 conv).
HEAD_LAYOUT = [
    ("beat", 1),
    ("downbeat", 1),
    ("boundary", 1),
    ("state", N_STATES),
    ("tension", 1),
    ("energy", 1),
    ("bars_to_drop", 1),
]
HEAD_CHANNELS = sum(n for _, n in HEAD_LAYOUT)


# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class ModelConfig:
    """Hyper-parameters of one model size (stored in checkpoints)."""

    size: str = "small"
    stem_channels: int = 8  # channels of the 2D stem
    fast_channels: int = 64  # channels of the frame-rate trunk
    fast_dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    slow_channels: int = 80  # channels of the 1/8-rate trunk
    slow_dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    head_channels: int = 64  # hidden width of the output head
    kernel: int = 3  # temporal kernel size of all TCN convs
    dropout: float = 0.1  # channel dropout inside residual blocks (train only)

    def to_dict(self) -> dict:
        """Plain dict for checkpoints / JSON."""
        return asdict(self)


# Size presets: tiny ~0.1 M, small ~0.3 M, base ~0.9 M parameters.
SIZES: dict[str, ModelConfig] = {
    "tiny": ModelConfig(size="tiny", stem_channels=6, fast_channels=40, slow_channels=40, head_channels=32),
    "small": ModelConfig(size="small", stem_channels=8, fast_channels=64, slow_channels=80, head_channels=64),
    "base": ModelConfig(size="base", stem_channels=12, fast_channels=112, slow_channels=136, head_channels=96),
}


# ── Streaming state helpers ──────────────────────────────────────────────────


def _take_buffer(state: dict | None, key: str, default: torch.Tensor) -> torch.Tensor:
    """Returns the stored left-context buffer `key` or the zero default."""
    if state is None or key not in state:
        return default
    return state[key]


# ── Layers ───────────────────────────────────────────────────────────────────


class CausalConv1d(nn.Module):
    """Conv1d that only looks at the past: left context comes from a buffer
    (zeros at stream start, the previous chunk's tail while streaming)."""

    def __init__(self, cin: int, cout: int, kernel: int, dilation: int = 1, name: str = "") -> None:
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)
        self.context = (kernel - 1) * dilation  # frames of left context needed
        self.name = name  # unique key into the streaming state

    def forward(self, x: torch.Tensor, state: dict | None, new_state: dict | None) -> torch.Tensor:
        """x: (B, C, T) -> (B, Cout, T)."""
        if self.context == 0:
            return self.conv(x)
        zeros = x.new_zeros(x.shape[0], x.shape[1], self.context)
        buf = _take_buffer(state, self.name, zeros)
        xin = torch.cat([buf, x], dim=2)
        if new_state is not None:
            new_state[self.name] = xin[:, :, -self.context :].detach()
        return self.conv(xin)


class CausalConv2d(nn.Module):
    """Conv2d over (freq, time): 'same' padding over frequency, causal buffer
    over time (last dim)."""

    def __init__(self, cin: int, cout: int, kf: int, kt: int, name: str = "") -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, (kf, kt), padding=(kf // 2, 0))
        self.context = kt - 1
        self.name = name

    def forward(self, x: torch.Tensor, state: dict | None, new_state: dict | None) -> torch.Tensor:
        """x: (B, C, F, T) -> (B, Cout, F, T)."""
        zeros = x.new_zeros(x.shape[0], x.shape[1], x.shape[2], self.context)
        buf = _take_buffer(state, self.name, zeros)
        xin = torch.cat([buf, x], dim=3)
        if new_state is not None:
            new_state[self.name] = xin[:, :, :, -self.context :].detach()
        return self.conv(xin)


class ResBlock(nn.Module):
    """Residual TCN block: causal dilated conv -> BN -> ELU -> dropout -> 1x1 conv -> + skip."""

    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float, name: str) -> None:
        super().__init__()
        self.conv = CausalConv1d(channels, channels, kernel, dilation, name=name)
        self.norm = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout1d(dropout) if dropout > 0 else nn.Identity()
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor, state: dict | None, new_state: dict | None) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, T)."""
        h = F.elu(self.norm(self.conv(x, state, new_state)))
        return x + self.mix(self.drop(h))


class Stem(nn.Module):
    """2D frequency/time stem plus a raw-band skip, projected to C channels."""

    def __init__(self, stem: int, out: int) -> None:
        super().__init__()
        self.in_norm = nn.BatchNorm1d(N_MELS)
        self.c1 = CausalConv2d(1, stem, 3, 3, name="stem.c1")
        self.c2 = CausalConv2d(stem, stem, 3, 3, name="stem.c2")
        self.proj = nn.Conv1d(stem * (N_MELS // 4) + N_MELS, out, 1)

    def forward(self, x: torch.Tensor, state: dict | None, new_state: dict | None) -> torch.Tensor:
        """x: (B, 80, T) log-mel -> (B, C, T)."""
        x = self.in_norm(x)
        h = x.unsqueeze(1)  # (B, 1, 80, T)
        h = F.max_pool2d(F.elu(self.c1(h, state, new_state)), (2, 1))  # (B, S, 40, T)
        h = F.max_pool2d(F.elu(self.c2(h, state, new_state)), (2, 1))  # (B, S, 20, T)
        h = h.flatten(1, 2)  # (B, S*20, T)
        return F.elu(self.proj(torch.cat([h, x], dim=1)))


class CausalBlockPool(nn.Module):
    """Causal mean over aligned blocks of `factor` frames (absolute frame
    index), emitting one slow frame per completed block. Frames of an
    incomplete block are carried in the state until the block completes."""

    def __init__(self, factor: int, name: str) -> None:
        super().__init__()
        self.factor = factor
        self.name = name

    def forward(self, x: torch.Tensor, state: dict | None, new_state: dict | None) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, n_completed_blocks)."""
        pending = _take_buffer(state, self.name, x.new_zeros(x.shape[0], x.shape[1], 0))
        xin = torch.cat([pending, x], dim=2)
        n_blocks = xin.shape[2] // self.factor
        used = n_blocks * self.factor
        if new_state is not None:
            new_state[self.name] = xin[:, :, used:].detach()
        blocks = xin[:, :, :used].reshape(xin.shape[0], xin.shape[1], n_blocks, self.factor)
        return blocks.mean(dim=3)


# ── Model ────────────────────────────────────────────────────────────────────


class LiveNet(nn.Module):
    """Causal two-rate TCN; see module docstring."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = Stem(cfg.stem_channels, cfg.fast_channels)
        self.fast = nn.ModuleList(
            ResBlock(cfg.fast_channels, cfg.kernel, d, cfg.dropout, name=f"fast.{i}")
            for i, d in enumerate(cfg.fast_dilations)
        )
        self.pool = CausalBlockPool(SLOW_FACTOR, name="pool")
        self.slow_in = nn.Conv1d(cfg.fast_channels, cfg.slow_channels, 1)
        self.slow = nn.ModuleList(
            ResBlock(cfg.slow_channels, cfg.kernel, d, cfg.dropout, name=f"slow.{i}")
            for i, d in enumerate(cfg.slow_dilations)
        )
        self.head_hidden = nn.Conv1d(cfg.fast_channels + cfg.slow_channels, cfg.head_channels, 1)
        self.head_out = nn.Conv1d(cfg.head_channels, HEAD_CHANNELS, 1)

    # ── Receptive field ──────────────────────────────────────────────────────

    def receptive_field(self) -> int:
        """Analytic receptive field in frames (past frames incl. the current
        one that can influence an output). Matches the empirical check in
        test_model.py."""
        k = self.cfg.kernel
        stem = 2 * 2  # two time-kernel-3 convs: 2 frames of context each
        fast = sum((k - 1) * d for d in self.cfg.fast_dilations)
        slow_blocks = sum((k - 1) * d for d in self.cfg.slow_dilations)
        # Newest completed block may end up to factor frames earlier than t,
        # it covers `factor` frames, plus `slow_blocks` older blocks.
        slow = SLOW_FACTOR * (slow_blocks + 1) + (SLOW_FACTOR - 1)
        return 1 + stem + fast + max(slow - 1, 0)

    def receptive_field_seconds(self, fps: float = 22050 / 1024) -> float:
        """Receptive field in seconds at the given frame rate."""
        return self.receptive_field() / fps

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self, x: torch.Tensor, state: dict | None = None, return_state: bool = False
    ) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict]:
        """x: (B, T, 80) log1p mel. Returns a dict of per-frame outputs
        (see `split_heads`); with `return_state` also the streaming state to
        pass into the next call."""
        new_state: dict | None = {} if return_state else None
        b, t, _ = x.shape
        h = self.stem(x.transpose(1, 2), state, new_state)
        for blk in self.fast:
            h = blk(h, state, new_state)

        # Slow trunk over completed 8-frame blocks.
        s = self.pool(h, state, new_state)
        if s.shape[2] > 0:
            s = F.elu(self.slow_in(s))
            for blk in self.slow:
                s = blk(s, state, new_state)
        else:
            # No block completed in this (short) chunk: keep the slow buffers.
            s = s.new_zeros(b, self.cfg.slow_channels, 0)
            if new_state is not None and state is not None:
                new_state.update({k: v for k, v in state.items() if k.startswith("slow.")})

        # Sample-and-hold upsampling. `frame0` = absolute index of x[:, 0].
        frame0 = int(state["frame"]) if state is not None and "frame" in state else 0
        done_before = frame0 // SLOW_FACTOR  # blocks completed before this chunk
        last_slow = _take_buffer(state, "last_slow", s.new_zeros(b, s.shape[1], 1))
        seq = torch.cat([last_slow, s], dim=2)  # index 0 = newest block before chunk
        abs_t = torch.arange(frame0, frame0 + t, device=x.device)
        idx = (abs_t + 1) // SLOW_FACTOR - done_before  # into seq
        up = seq.index_select(2, idx)
        if new_state is not None:
            new_state["last_slow"] = seq[:, :, -1:].detach()
            new_state["frame"] = frame0 + t

        z = torch.cat([h, up], dim=1)
        z = self.head_out(F.elu(self.head_hidden(z)))
        out = split_heads(z)
        return (out, new_state) if return_state else out


def split_heads(z: torch.Tensor) -> dict[str, torch.Tensor]:
    """(B, 11, T) head output -> dict of (B, T) / (B, T, 5) tensors.
    beat/downbeat/boundary/state stay logits; tension/energy are sigmoid
    0..1; bars_to_drop is 0..16 bars (16 * sigmoid)."""
    out: dict[str, torch.Tensor] = {}
    i = 0
    for name, n in HEAD_LAYOUT:
        part = z[:, i : i + n, :]
        i += n
        if n == 1:
            part = part[:, 0, :]
        else:
            part = part.transpose(1, 2)
        out[name] = part
    out["tension"] = torch.sigmoid(out["tension"])
    out["energy"] = torch.sigmoid(out["energy"])
    out["bars_to_drop"] = BARS_CAP * torch.sigmoid(out["bars_to_drop"])
    return out


# ── Factory ──────────────────────────────────────────────────────────────────


def build_model(size: str | ModelConfig = "small", **overrides) -> LiveNet:
    """Builds a model from a size preset (tiny/small/base) or a config,
    optionally overriding config fields."""
    if isinstance(size, ModelConfig):
        cfg = size
    elif isinstance(size, dict):
        cfg = ModelConfig(**size)
    else:
        if size not in SIZES:
            raise ValueError(f"unknown size {size!r}, expected one of {list(SIZES)}")
        cfg = ModelConfig(**SIZES[size].to_dict())
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return LiveNet(cfg)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick overview of the presets.
    for name in SIZES:
        m = build_model(name)
        rf = m.receptive_field()
        print(f"{name:5s} params={count_parameters(m):>8,d} rf={rf} frames ({rf / (22050 / 1024):.1f} s)")
