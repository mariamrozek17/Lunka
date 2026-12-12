"""Multi-label BCEWithLogits loss with optional positive-class weighting and sample masking."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEWithLogitsLoss(nn.Module):
    """Computes masked binary cross-entropy with logits for multi-label classification."""

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight: torch.Tensor | None = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return scalar mean BCE loss over unmasked entries."""
        loss = F.binary_cross_entropy_with_logits(
            logits.float(),
            targets.float(),
            pos_weight=self.pos_weight,
            reduction="none",
        )
        if mask is None:
            return loss.mean()

        mask_f = mask.float()
        masked_loss = loss * mask_f
        denom = mask_f.sum().clamp_min(1.0)
        return masked_loss.sum() / denom
