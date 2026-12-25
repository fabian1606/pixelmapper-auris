"""Pattern model v4: the v3 network plus an explicit repetition sensor, and a
second network for the beat grid.

Why: "the pattern switches" means "this bar no longer repeats the previous
ones". The plain TCN has to discover that comparison itself, at a lag that
depends on the tempo, and did not (switch hits none of the user's marks).
`LagFeatures` computes it directly: how similar the newest moment is to the
music 0.2 .. 8 s ago, for every lag (a causal self-similarity band). No
learned parameters; a ring buffer of 8 s is all it needs live.

`LagNet`   = PatternNet + lag branch, injected through zero-initialised layers:
             at step 0 it equals the network it was started from.
`DuoNet`   = LagNet for all behaviour heads + a PatternNet fine-tuned on real
             music for beat / downbeat / boundary (the two tasks hurt each
             other in one trunk; both networks are ~0.3-0.4 M parameters).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gen.pattern.common import CHANNELS, N_OUT, SL_GRID
from gen.pattern.pattern_model import PatternNet

from model import SLOW_FACTOR, ModelConfig  # noqa: E402  (train/model.py)

MIN_LAG, MAX_LAG = 4, 172  # frames: 0.19 .. 8.0 s
N_LAGS = MAX_LAG - MIN_LAG + 1
BLOCKS = (1, 5)  # comparison windows in 8-frame blocks: 0.37 s and 1.9 s (about a bar)
TENSION = CHANNELS.index("tension")
CHUNK = 256  # frames compared per matrix product (bounds memory on full tracks)


def _causal_mean(x: torch.Tensor, n: int) -> torch.Tensor:
    """(B, T, D) -> mean over the last n frames (zeros before the start)."""
    return F.avg_pool1d(F.pad(x.transpose(1, 2), (n - 1, 0)), n, 1).transpose(1, 2)


class LagFeatures(nn.Module):
    """(B, T, 80) log mel -> (B, 4, T // 8, N_LAGS): normalised similarity of the
    newest block(s) to the music `lag` frames earlier. Channels: {timbre,
    rhythm} x BLOCKS. Block k uses frames <= 8k + 7 only."""

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        k = t // SLOW_FACTOR
        c = x[:, : k * SLOW_FACTOR].reshape(b, k * SLOW_FACTOR, 20, 4).mean(3)
        views = (c - c.mean(2, keepdim=True), c - _causal_mean(c, 43))  # spectral shape | movement in time
        out = []
        blk = lambda v: v.reshape(b, -1, SLOW_FACTOR, v.shape[2]).mean(2)  # noqa: E731
        for z in views:
            pad = F.pad(z, (0, 0, MAX_LAG, 0))
            num = []
            for s in range(0, z.shape[1], CHUNK):
                q = z[:, s : s + CHUNK]
                n, w = q.shape[1], q.shape[1] + MAX_LAG
                g = torch.bmm(q, pad[:, s : s + w].transpose(1, 2))  # column j = frame s + j - MAX_LAG
                # Row i, columns i .. i + N_LAGS - 1 = lags MAX_LAG .. MIN_LAG: a sheared view, no copy.
                num.append(blk(g.as_strided((b, n, N_LAGS), (n * w, w + 1, 1))))
            num = torch.cat(num, 1).flip(2)
            den = blk((pad * pad).sum(2)[:, : k * SLOW_FACTOR + N_LAGS - 1].unfold(1, N_LAGS, 1)).flip(2)
            own = (z * z).sum(2, keepdim=True)
            own = blk(own)
            for w in BLOCKS:
                a, d, o = (_causal_mean(v, w) for v in (num, den, own))
                out.append(a / torch.sqrt(d * o + 1e-4))
        return torch.stack(out, 1)


class LagNet(PatternNet):
    """PatternNet whose slow trunk and heads also see the lag features."""

    def __init__(self, cfg: ModelConfig, lag_channels: int = 96, wide: int = 128, suspense: bool = False) -> None:
        super().__init__(cfg)
        n_out = N_OUT + int(suspense)  # last channel: suspense by holding back (listener_data.py, "anticipation_points")
        if suspense:
            self.head_out = nn.Conv1d(cfg.head_channels, n_out, 1)
        self.lag = LagFeatures()
        # Along the lag axis: local peak detectors, then all lags to one vector per block.
        self.lag_conv = nn.Sequential(nn.Conv2d(8, 16, (1, 5), stride=(1, 2)), nn.ELU(),
                                      nn.Conv2d(16, 16, (1, 5), stride=(1, 2)), nn.ELU())
        n = ((N_LAGS - 5) // 2 + 1 - 5) // 2 + 1
        self.lag_in = nn.Conv1d(16 * n, lag_channels, 1)
        self.lag_drop = nn.Dropout(0.1)
        self.lag_to_slow = nn.Conv1d(lag_channels, cfg.slow_channels, 1)
        self.extra_hidden = nn.Conv1d(cfg.fast_channels + cfg.slow_channels + lag_channels, wide, 1)
        self.extra_out = nn.Conv1d(wide, n_out, 1)
        for m in (self.lag_to_slow, self.extra_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast trunk, held slow trunk and held lag features, (B, channels, T) each."""
        b, t, _ = x.shape
        h = self.stem(x.transpose(1, 2), None, None)
        for blk in self.fast:
            h = blk(h, None, None)
        s = F.elu(self.slow_in(self.pool(h, None, None)))
        sim = self.lag(x)
        # Second half of the channels: change against the similarity two blocks-of-a-bar earlier.
        prev = F.pad(sim, (0, 0, 5, 0))[:, :, : sim.shape[2]]
        g = self.lag_conv(torch.cat([sim, sim - prev], 1))  # (B, 16, K, n)
        g = self.lag_drop(F.elu(self.lag_in(g.permute(0, 1, 3, 2).flatten(1, 2))))
        s = s + self.lag_to_slow(g)
        for blk in self.slow:
            s = blk(s, None, None)
        # Sample-and-hold of the newest completed block (as PatternNet).
        idx = (torch.arange(t, device=x.device) + 1) // SLOW_FACTOR
        hold = lambda v: torch.cat([v.new_zeros(b, v.shape[1], 1), v], 2).index_select(2, idx)  # noqa: E731
        return h, hold(s), hold(g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, up, g = self.hidden(x)
        base = self.head_out(F.elu(self.head_hidden(torch.cat([h, up], 1))))
        return base + self.extra_out(F.elu(self.extra_hidden(torch.cat([h, up, g], 1))))


class BothWaysNet(nn.Module):
    """Teacher only, never live: one LagNet trunk hears the song forwards, one backwards, the heads see both. So every
    moment knows about a minute of what comes after it (a build-up knows its drop, a fill the bar after it)."""

    def __init__(self, cfg: ModelConfig, lag_channels: int = 96, wide: int = 128, suspense: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.past, self.future = (LagNet(cfg, lag_channels, wide, suspense) for _ in range(2))
        for net in (self.past, self.future):  # their own heads are not used
            net.head_hidden = net.head_out = net.extra_hidden = net.extra_out = None
        n = 2 * (cfg.fast_channels + cfg.slow_channels + lag_channels)
        self.mix = nn.Sequential(nn.Conv1d(n, 2 * wide, 1), nn.ELU(), nn.Dropout(cfg.dropout), nn.Conv1d(2 * wide, wide, 1), nn.ELU(),
                                 nn.Conv1d(wide, N_OUT + int(suspense), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.past.hidden(x), self.future.hidden(x.flip(1))
        return self.mix(torch.cat([*a, *(v.flip(2) for v in b)], 1))


class DuoNet(nn.Module):
    """Behaviour heads from `pattern`, beat / downbeat / boundary from `grid`. A suspense output of `pattern` is
    dropped, or with `suspense_mix` merged into Tension (the larger of the two counts). `tension_cfg`: a third
    network supplies Tension alone (v7.1: the user prefers v6's Tension with v7's events)."""

    def __init__(self, cfg: ModelConfig, grid_cfg: ModelConfig, suspense_mix: bool = False, tension_cfg: ModelConfig | None = None, **lag) -> None:
        super().__init__()
        self.cfg, self.grid_cfg, self.suspense_mix = cfg, grid_cfg, suspense_mix
        self.pattern, self.grid = LagNet(cfg, **lag), PatternNet(grid_cfg)
        self.tension = LagNet(tension_cfg) if tension_cfg else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p, g = self.pattern(x), self.grid(x)
        out = torch.cat([g[:, SL_GRID], p[:, SL_GRID.stop : N_OUT]], 1)
        if self.tension is not None:
            out[:, TENSION] = self.tension(x)[:, TENSION]
        if self.suspense_mix:
            out[:, TENSION] = torch.maximum(out[:, TENSION], p[:, N_OUT])
        return out
