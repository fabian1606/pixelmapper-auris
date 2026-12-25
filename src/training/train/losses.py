"""Multi-task loss of the model.

- beat / downbeat: BCE with positive weighting on widened targets
  (event frame 1.0, +-1 frame 0.5).
- boundary: BCE with a gaussian soft target (sigma ~0.25 s, truncated at
  +-0.5 s) — section starts are only defined to a fraction of a second.
- state: cross entropy with class weights (rare buildup/drop/breakdown).
- tension / energy: Huber (smooth L1) on 0..1.
- bars_to_drop: Huber on bars / 16, masked to frames with a target (>= 0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from model import BARS_CAP

# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class LossConfig:
    """Loss weights and target shaping."""

    weights: dict[str, float] = field(default_factory=lambda: {
        "beat": 1.0,
        "downbeat": 1.0,
        "boundary": 0.5,
        "state": 1.0,
        "tension": 1.0,
        "energy": 0.5,
        "bars_to_drop": 0.5,
    })
    pos_weight: dict[str, float] = field(default_factory=lambda: {
        "beat": 4.0,
        "downbeat": 10.0,
        "boundary": 8.0,
    })
    widen_weight: float = 0.5  # soft target of the +-1 frame neighbours
    boundary_sigma_s: float = 0.25  # gaussian soft boundary target
    boundary_halfwidth_s: float = 0.5  # truncation of the boundary target
    huber_delta: float = 0.1  # for tension / energy / bars (0..1 scale)
    fps: float = 22050.0 / 1024.0

    def to_dict(self) -> dict:
        """Plain dict for checkpoints / JSON."""
        return asdict(self)


# ── Target shaping ───────────────────────────────────────────────────────────


def widen_events(y: torch.Tensor, weight: float) -> torch.Tensor:
    """(B, T) 0/1 -> soft target: 1 at events, `weight` at +-1 frame."""
    y = y.float()
    nb = F.max_pool1d(y.unsqueeze(1), 3, 1, 1)[:, 0]
    return torch.maximum(y, weight * nb)


def soft_boundary(y: torch.Tensor, sigma_frames: float, half: int) -> torch.Tensor:
    """(B, T) 0/1 -> max over events of a truncated gaussian (peak 1)."""
    y = y.float().unsqueeze(1)
    if half <= 0:
        return y[:, 0]
    # Max of shifted, weighted copies keeps the peak at 1 for close events.
    out = y.clone()
    for d in range(1, half + 1):
        w = float(torch.exp(torch.tensor(-0.5 * (d / sigma_frames) ** 2)))
        left = F.pad(y[:, :, d:], (0, d))
        right = F.pad(y[:, :, :-d], (d, 0))
        out = torch.maximum(out, w * torch.maximum(left, right))
    return out[:, 0]


# ── Loss ─────────────────────────────────────────────────────────────────────


class LiveLoss(torch.nn.Module):
    """Weighted sum of all task losses; returns (total, parts)."""

    def __init__(self, cfg: LossConfig | None = None, state_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()
        sw = state_weights if state_weights is not None else torch.ones(5)
        self.register_buffer("state_weights", sw.float())

    def _bce(self, logits: torch.Tensor, target: torch.Tensor, pos_weight: float) -> torch.Tensor:
        """Mean BCE with logits; positive (soft) targets weighted."""
        pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)

    def forward(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """out: model outputs, batch: labels (B, T). Returns the total loss and
        a dict of float parts for logging."""
        cfg = self.cfg
        parts: dict[str, torch.Tensor] = {}
        parts["beat"] = self._bce(out["beat"], widen_events(batch["beat"], cfg.widen_weight), cfg.pos_weight["beat"])
        parts["downbeat"] = self._bce(out["downbeat"], widen_events(batch["downbeat"], cfg.widen_weight),
                                      cfg.pos_weight["downbeat"])
        sigma = cfg.boundary_sigma_s * cfg.fps
        half = int(round(cfg.boundary_halfwidth_s * cfg.fps))
        parts["boundary"] = self._bce(out["boundary"], soft_boundary(batch["boundary"], sigma, half),
                                      cfg.pos_weight["boundary"])
        logits = out["state"].reshape(-1, out["state"].shape[-1])
        parts["state"] = F.cross_entropy(logits, batch["state"].reshape(-1).long(), weight=self.state_weights)
        parts["tension"] = F.smooth_l1_loss(out["tension"], batch["tension"].float(), beta=cfg.huber_delta)
        parts["energy"] = F.smooth_l1_loss(out["energy"], batch["energy"].float(), beta=cfg.huber_delta)
        btd = batch["bars_to_drop"].float()
        mask = btd >= 0
        if mask.any():
            parts["bars_to_drop"] = F.smooth_l1_loss(out["bars_to_drop"][mask] / BARS_CAP, btd[mask] / BARS_CAP,
                                                     beta=cfg.huber_delta)
        else:
            parts["bars_to_drop"] = out["bars_to_drop"].sum() * 0.0
        total = sum(cfg.weights.get(k, 0.0) * v for k, v in parts.items())
        # One device sync for all logged parts.
        vals = torch.stack([v.detach() for v in parts.values()]).tolist()
        return total, dict(zip(parts.keys(), vals))
