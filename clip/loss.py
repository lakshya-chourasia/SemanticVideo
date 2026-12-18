"""
Symmetric contrastive cross-entropy loss from Figure 3 of Radford et al. (2021).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SymmetricContrastiveLoss(nn.Module):
    """
    Computes the symmetric N-pair cross-entropy loss over pairwise
    scaled cosine similarity logits of shape [N, N].
    """

    def forward(
        self, logits_per_image: torch.Tensor, logits_per_text: torch.Tensor
    ) -> torch.Tensor:
        batch_size = logits_per_image.shape[0]
        labels = torch.arange(batch_size, device=logits_per_image.device)
        loss_i = F.cross_entropy(logits_per_image, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        return (loss_i + loss_t) / 2.0
