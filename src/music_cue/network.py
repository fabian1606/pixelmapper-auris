"""The two causal networks behind the model: `pattern` (tension and changes) and `grid` (beat, bar, sections).

Both are temporal convolutional networks at two speeds. A small 2D stem over frequency and time feeds a fast trunk at the frame
rate (dilations 1..64); averages over blocks of 8 frames feed a slow trunk (dilations 1..32); together they see 59.5 s. `pattern`
also gets a repetition sensor without parameters: how similar the newest moment is to the music 0.2 to 8 s earlier, for every lag.
Layer names match the training code (src/training), so its checkpoints load unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

BLOCK = 8  # frames per step of the slow trunk
MIN_LAG, MAX_LAG = 4, 172  # frames: 0.19 .. 8.0 s
N_LAGS = MAX_LAG - MIN_LAG + 1


class Past1d(nn.Module):
    """1D convolution over time that sees the past only (zeros before the start)."""

    def __init__(self, a: int, b: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.conv, self.context = nn.Conv1d(a, b, kernel, dilation=dilation), (kernel - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.context, 0)))


class Past2d(nn.Module):
    """3 x 3 convolution over (frequency, time), causal in time."""

    def __init__(self, a: int, b: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(a, b, 3, padding=(1, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (2, 0)))


class Residual(nn.Module):
    """Dilated convolution, batch norm, ELU, 1x1 convolution, skip connection."""

    def __init__(self, n: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.conv, self.norm, self.mix = Past1d(n, n, kernel, dilation), nn.BatchNorm1d(n), nn.Conv1d(n, n, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mix(F.elu(self.norm(self.conv(x))))


class Stem(nn.Module):
    """Two 2D layers over the mel bands plus the bands themselves."""

    def __init__(self, n: int, out: int, bands: int = 80) -> None:
        super().__init__()
        self.in_norm, self.c1, self.c2 = nn.BatchNorm1d(bands), Past2d(1, n), Past2d(n, n)
        self.proj = nn.Conv1d(n * (bands // 4) + bands, out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(x)
        h = F.max_pool2d(F.elu(self.c1(x[:, None])), (2, 1))
        h = F.max_pool2d(F.elu(self.c2(h)), (2, 1))
        return F.elu(self.proj(torch.cat([h.flatten(1, 2), x], 1)))


def repetition(x: torch.Tensor) -> torch.Tensor:
    """(B, T, 80) log mel -> (B, 4, T // 8, 169): similarity of the newest 0.4 s / 1.9 s to the music every lag ago, once by
    spectral shape and once by movement in time."""
    b, k = x.shape[0], x.shape[1] // BLOCK
    c = x[:, : k * BLOCK].reshape(b, k * BLOCK, 20, 4).mean(3)
    past = lambda v, n: F.avg_pool1d(F.pad(v.transpose(1, 2), (n - 1, 0)), n, 1).transpose(1, 2)  # noqa: E731
    blocks = lambda v: v.reshape(b, -1, BLOCK, v.shape[2]).mean(2)  # noqa: E731
    out = []
    for z in (c - c.mean(2, keepdim=True), c - past(c, 43)):
        pad = F.pad(z, (0, 0, MAX_LAG, 0))
        num = []
        for s in range(0, z.shape[1], 256):
            q = z[:, s : s + 256]
            n, w = q.shape[1], q.shape[1] + MAX_LAG
            g = torch.bmm(q, pad[:, s : s + w].transpose(1, 2))
            num.append(blocks(g.as_strided((b, n, N_LAGS), (n * w, w + 1, 1))))
        top = torch.cat(num, 1).flip(2)
        then = blocks((pad * pad).sum(2)[:, : k * BLOCK + N_LAGS - 1].unfold(1, N_LAGS, 1)).flip(2)
        now = blocks((z * z).sum(2, keepdim=True))
        for w in (1, 5):
            out.append(past(top, w) / torch.sqrt(past(then, w) * past(now, w) + 1e-4))
    return torch.stack(out, 1)


class GridNet(nn.Module):
    """Beat, downbeat and section change (first three output channels)."""

    def __init__(self, c: dict, outputs: int) -> None:
        super().__init__()
        self.stem = Stem(c["stem_channels"], c["fast_channels"])
        self.fast = nn.ModuleList(Residual(c["fast_channels"], c["kernel"], d) for d in c["fast_dilations"])
        self.slow_in = nn.Conv1d(c["fast_channels"], c["slow_channels"], 1)
        self.slow = nn.ModuleList(Residual(c["slow_channels"], c["kernel"], d) for d in c["slow_dilations"])
        self.head_hidden = nn.Conv1d(c["fast_channels"] + c["slow_channels"], c["head_channels"], 1)
        self.head_out = nn.Conv1d(c["head_channels"], outputs, 1)

    def trunks(self, x: torch.Tensor, extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast features and slow features held at the frame rate."""
        h = self.stem(x.transpose(1, 2))
        for layer in self.fast:
            h = layer(h)
        n = h.shape[2] // BLOCK
        s = F.elu(self.slow_in(h[:, :, : n * BLOCK].reshape(*h.shape[:2], n, BLOCK).mean(3)))
        s = s if extra is None else s + extra
        for layer in self.slow:
            s = layer(s)
        return h, hold(s, h.shape[2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_out(F.elu(self.head_hidden(torch.cat(self.trunks(x), 1))))


def hold(v: torch.Tensor, frames: int) -> torch.Tensor:
    """Every frame gets the newest finished block (zeros before the first)."""
    idx = (torch.arange(frames, device=v.device) + 1) // BLOCK
    return torch.cat([v.new_zeros(*v.shape[:2], 1), v], 2).index_select(2, idx)


class PatternNet(GridNet):
    """Tension, changes and song state; GridNet plus the repetition sensor."""

    def __init__(self, c: dict, outputs: int) -> None:
        super().__init__(c, outputs)
        n, wide = c["lag_channels"], c["wide"]
        self.lag_conv = nn.Sequential(nn.Conv2d(8, 16, (1, 5), stride=(1, 2)), nn.ELU(), nn.Conv2d(16, 16, (1, 5), stride=(1, 2)), nn.ELU())
        self.lag_in = nn.Conv1d(16 * (((N_LAGS - 5) // 2 + 1 - 5) // 2 + 1), n, 1)
        self.lag_to_slow = nn.Conv1d(n, c["slow_channels"], 1)
        self.extra_hidden = nn.Conv1d(c["fast_channels"] + c["slow_channels"] + n, wide, 1)
        self.extra_out = nn.Conv1d(wide, outputs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sim = repetition(x)
        before = F.pad(sim, (0, 0, 5, 0))[:, :, : sim.shape[2]]  # the same comparison 1.9 s earlier
        g = self.lag_conv(torch.cat([sim, sim - before], 1))
        g = F.elu(self.lag_in(g.permute(0, 1, 3, 2).flatten(1, 2)))
        h, s = self.trunks(x, self.lag_to_slow(g))
        base = self.head_out(F.elu(self.head_hidden(torch.cat([h, s], 1))))
        return base + self.extra_out(F.elu(self.extra_hidden(torch.cat([h, s, hold(g, h.shape[2])], 1))))


class CueNet(nn.Module):
    """Both networks; returns probabilities (B, channels, T), channel names in config.json."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.outputs, self.states = len(config["channels"]), slice(*config["state_channels"])
        self.pattern = PatternNet(config["pattern"], self.outputs + 1)  # last output: slow suspense, trained but not used
        self.grid = GridNet(config["grid"], self.outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.grid(x)[:, :3], self.pattern(x)[:, 3 : self.outputs]], 1)
        p = torch.sigmoid(z)
        p[:, self.states] = torch.softmax(z[:, self.states], 1)
        return p
