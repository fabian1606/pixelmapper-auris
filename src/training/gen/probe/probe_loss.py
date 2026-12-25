"""Loss of the probe: the beat / downbeat / boundary terms of the live model's
`LiveLoss` (src/training/train/losses.py), same target shaping,
positive weights and task weights; the other heads are not part of the probe."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gen.probe.common import HEADS  # also puts train/ on sys.path

from losses import LossConfig, soft_boundary, widen_events  # noqa: E402  (train/losses.py)


class ProbeLoss(torch.nn.Module):
    """Weighted BCE over the three event heads; returns (total, parts)."""

    def __init__(self, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()

    def forward(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """out: probe logits (B, T) per head, batch: 0/1 event labels (B, T)."""
        cfg = self.cfg
        targets = {
            # 1 at the event, 0.5 at +-1 frame (as in losses.py).
            "beat": widen_events(batch["beat"], cfg.widen_weight),
            "downbeat": widen_events(batch["downbeat"], cfg.widen_weight),
            # Gaussian soft boundary, sigma 0.25 s, cut at +-0.5 s.
            "boundary": soft_boundary(batch["boundary"], cfg.boundary_sigma_s * cfg.fps,
                                      int(round(cfg.boundary_halfwidth_s * cfg.fps))),
        }
        parts = {}
        for k in HEADS:
            pw = torch.tensor(cfg.pos_weight[k], device=out[k].device, dtype=out[k].dtype)
            parts[k] = F.binary_cross_entropy_with_logits(out[k], targets[k], pos_weight=pw)
        total = sum(cfg.weights[k] * v for k, v in parts.items())
        vals = torch.stack([v.detach() for v in parts.values()]).tolist()  # one device sync
        return total, dict(zip(parts.keys(), vals))
