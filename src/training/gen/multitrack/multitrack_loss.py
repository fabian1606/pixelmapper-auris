"""Loss of the multitrack rows of a batch: joins and drop-outs with their salience, nothing else.

The counterpart of pattern/finetune_listener.listener_loss for these songs. That one must not be used here: it also
trains Tension and pattern switches, which are not labelled in this set (zeros would be learned as "no tension").
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gen.multitrack.multitrack_data import frame_mask
from gen.pattern.common import SL_EVENT, SL_SAL
from gen.pattern.pattern_data import COL
from gen.pattern.pattern_loss import EVENT_POS


def multitrack_loss(z: torch.Tensor, lab: torch.Tensor, neg: float = 1.0) -> torch.Tensor:
    """z (B, C, L) logits, lab (B, L, K) from PatternSampler. `neg` = weight of "nothing happens here" frames; they
    are computed, not overheard, so 1 is justified."""
    m = frame_mask(lab).float()
    y = lab[:, :, COL["soft"]].float().transpose(1, 2) / 255
    s = lab[:, :, COL["salw"]].float().transpose(1, 2) / 255
    b = F.binary_cross_entropy_with_logits(z[:, SL_EVENT], y, pos_weight=torch.tensor(EVENT_POS, device=z.device), reduction="none")
    ev = (b * torch.where(y > 0, 1 + 2 * s, neg) * m).sum() / m.sum().clamp_min(1)
    ms = m * (s > 0)
    sal = (F.smooth_l1_loss(torch.sigmoid(z[:, SL_SAL]), s, beta=0.1, reduction="none") * ms).sum() / ms.sum().clamp_min(1)
    return ev + 0.8 * sal
