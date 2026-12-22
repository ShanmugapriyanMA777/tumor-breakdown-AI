"""Loss functions supporting class imbalance weighting, soft labels, and Focal Loss."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """Binary focal loss accepting logits and hard or soft targets in [0, 1]."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.5, pos_weight: Optional[float] = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype) if self.pos_weight else None
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pw)
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        return focal.mean()


def build_loss(
    loss_name: str = "bce",
    pos_weight: Optional[float] = None,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.5,
    device: Optional[torch.device] = None,
) -> nn.Module:
    name = (loss_name or "bce").lower()
    if name == "focal":
        return BinaryFocalLoss(gamma=focal_gamma, alpha=focal_alpha, pos_weight=pos_weight)
    if pos_weight is not None and abs(pos_weight - 1.0) > 1e-3:
        pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    return nn.BCEWithLogitsLoss()
