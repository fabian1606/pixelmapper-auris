"""Loss of the pattern model.

Label matrix per sample (B, T, len(LABEL_COLS)) uint8, see pattern_data.py.
Heads with real labels (beat / downbeat / boundary) are trained on every
sample, with the probe's target shaping and weights; all other heads only on
generated samples (`is_gen` mask), so real batches never push them around.

    events    BCE on the soft target (targets.soft_events), positives weighted by salience
    salience  smooth L1 on the frames of an event's window only
    fade      BCE;  state: class-weighted cross-entropy
    regs      smooth L1 on the sigmoid (tension: frames with tension > 0 weigh more)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gen.pattern.common import EVENTS, FRAMES, REGS, SL_EVENT, SL_FRAME, SL_GRID, SL_REG, SL_SAL, SL_STATE
from gen.pattern.pattern_data import COL

from losses import soft_boundary, widen_events  # noqa: E402  (train/losses.py)

GRID_POS = (4.0, 10.0, 8.0)  # beat, downbeat, boundary (as train/losses.py)
GRID_W = (1.0, 1.0, 0.5)
EVENT_POS = 4.0
FADE_POS = 5.0
# Inverse-sqrt frequency weights of groove / breakdown / buildup / drop / silence, mean ~1.
STATE_W = (0.45, 1.25, 1.6, 2.3, 3.5)
REG_W = {"energy": 2.5, "tension": 10.0, "same1": 2.5, "same4": 2.5, "age": 2.5}
PARTS = ("grid", "event", "sal", "fade", "state", "reg")
PART_W = {"grid": 1.0, "event": 1.0, "sal": 2.5, "fade": 0.5, "state": 0.5, "reg": 1.0}


class PatternLoss(torch.nn.Module):
    """Weighted multi-task loss; returns (total, parts)."""

    def __init__(self, fps: float, grid_real_only: bool = False) -> None:
        super().__init__()
        # J5: in batches that contain real chunks, average the grid loss over the real rows only
        # (generated rows then train the pattern heads alone; generated-only batches are unchanged).
        self.grid_real_only = grid_real_only
        self.sigma = 0.25 * fps  # boundary gaussian (as train/losses.py)
        self.half = int(round(0.5 * fps))

    def forward(self, logits: torch.Tensor, lab: torch.Tensor, is_gen: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """logits (B, N_OUT, T), lab (B, T, K) uint8, is_gen (B,) bool."""
        dev = logits.device
        parts: dict[str, torch.Tensor] = {}
        # Grid heads: every sample.
        rows = ~is_gen if self.grid_real_only and bool((~is_gen).any()) else torch.ones_like(is_gen)
        g = lab[rows][:, :, COL["grid"]].float()
        grid_logits = logits[rows][:, SL_GRID]
        tg = [widen_events(g[:, :, 0], 0.5), widen_events(g[:, :, 1], 0.5), soft_boundary(g[:, :, 2], self.sigma, self.half)]
        parts["grid"] = sum(
            w * F.binary_cross_entropy_with_logits(grid_logits[:, i], tg[i], pos_weight=torch.tensor(pw, device=dev))
            for i, (w, pw) in enumerate(zip(GRID_W, GRID_POS)))
        zero = logits.sum() * 0.0
        if not bool(is_gen.any()):
            parts.update({k: zero for k in PARTS[1:]})
        else:
            lg, lb = logits[is_gen], lab[is_gen]
            soft = lb[:, :, COL["soft"]].float().transpose(1, 2) / 255.0
            salw = lb[:, :, COL["salw"]].float().transpose(1, 2) / 255.0
            bce = F.binary_cross_entropy_with_logits(lg[:, SL_EVENT], soft, pos_weight=torch.tensor(EVENT_POS, device=dev),
                                                     reduction="none")
            parts["event"] = (bce * (1.0 + 2.0 * salw)).mean() * len(EVENTS) / 2.0
            m = salw > 0
            sal_err = F.smooth_l1_loss(torch.sigmoid(lg[:, SL_SAL]), salw, beta=0.1, reduction="none")
            parts["sal"] = (sal_err * m).sum() / m.sum().clamp_min(1)
            parts["fade"] = F.binary_cross_entropy_with_logits(
                lg[:, SL_FRAME], lb[:, :, COL["act"]].float().transpose(1, 2), pos_weight=torch.tensor(FADE_POS, device=dev)) * len(FRAMES)
            parts["state"] = F.cross_entropy(lg[:, SL_STATE], lb[:, :, COL["state"]][:, :, 0].long(),
                                             weight=torch.tensor(STATE_W, device=dev))
            reg_t = lb[:, :, COL["reg"]].float().transpose(1, 2) / 255.0
            err = F.smooth_l1_loss(torch.sigmoid(lg[:, SL_REG]), reg_t, beta=0.1, reduction="none")
            w = torch.ones_like(err)
            ti = REGS.index("tension")
            w[:, ti] = 1.0 + 4.0 * (reg_t[:, ti] > 0.02)
            per = (err * w).mean(dim=(0, 2))
            parts["reg"] = sum(REG_W[name] * per[i] for i, name in enumerate(REGS))
        total = sum(PART_W[k] * parts[k] for k in PARTS)
        vals = torch.stack([parts[k].detach() for k in PARTS]).tolist()  # one device sync
        return total, dict(zip(PARTS, vals))
