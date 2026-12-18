"""Loss functions: contrastive loss for Siamese training."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ContrastiveLoss(nn.Module):
    """Pull same-class pairs together, push different-class pairs apart (margin)."""

    def __init__(
        self,
        margin: float = 1.0,
        distance: Literal["euclidean", "cosine", "manhattan"] = "euclidean",
    ):
        super().__init__()
        if distance not in {"euclidean", "cosine", "manhattan"}:
            raise ValueError(f"Unknown distance metric '{distance}'.")
        if margin <= 0:
            raise ValueError(f"Margin must be positive, got {margin}.")
        self.margin = margin
        self.distance = distance

    def _compute_distance(self, emb1: Tensor, emb2: Tensor) -> Tensor:
        if self.distance == "euclidean":
            return F.pairwise_distance(emb1, emb2, p=2)
        if self.distance == "cosine":
            return 1.0 - F.cosine_similarity(emb1, emb2)
        return torch.sum(torch.abs(emb1 - emb2), dim=1)

    def forward(self, emb1: Tensor, emb2: Tensor, label: Tensor) -> Tensor:
        d = self._compute_distance(emb1, emb2)
        same = label * torch.pow(d, 2)
        diff = (1 - label) * torch.pow(torch.clamp(self.margin - d, min=0.0), 2)
        return torch.mean(same + diff)
