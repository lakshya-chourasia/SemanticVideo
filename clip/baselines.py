"""
Ablation baseline models from Section 2.2 & Figure 2 of Radford et al. (2021):
1. Bag-of-Words Prediction baseline (predicts multi-hot / BoW token targets)
2. Autoregressive Transformer Language Model baseline (predicts caption tokens)
Plus reported paper benchmark reference figures for comparison.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import ModifiedResNet, Transformer


class BoWPredictionBaseline(nn.Module):
    """
    Section 2.2 baseline: predicts a bag-of-words encoding over the vocabulary
    directly from the image encoder representation (3x faster than Transformer LM,
    4x slower than CLIP's contrastive objective).
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        embed_dim: int = 1024,
        image_resolution: int = 224,
        vision_layers: Tuple[int, int, int, int] = (3, 4, 6, 3),
        vision_width: int = 64,
    ):
        super().__init__()
        vision_heads = vision_width * 32 // 64
        self.visual = ModifiedResNet(
            layers=vision_layers,
            output_dim=embed_dim,
            heads=vision_heads,
            input_resolution=image_resolution,
            width=vision_width,
        )
        self.bow_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, images: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
        features = self.visual(images)
        logits = self.bow_head(features)

        # Build multi-hot bag-of-words target excluding padding token 0
        bow_target = torch.zeros_like(logits)
        bow_target.scatter_(1, target_tokens, 1.0)
        bow_target[:, 0] = 0.0
        return F.binary_cross_entropy_with_logits(logits, bow_target)


class CaptionLanguageModelBaseline(nn.Module):
    """
    Section 2.2 baseline: jointly trains an image encoder and an autoregressive
    Transformer language model from scratch to predict exact caption tokens.
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        context_length: int = 77,
        width: int = 512,
        layers: int = 12,
        heads: int = 8,
        image_resolution: int = 224,
    ):
        super().__init__()
        self.context_length = context_length
        self.visual = ModifiedResNet(
            layers=(3, 4, 6, 3),
            output_dim=width,
            heads=width // 64,
            input_resolution=image_resolution,
            width=64,
        )
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length + 1, width))
        nn.init.normal_(self.positional_embedding, std=0.01)

        mask = torch.empty(context_length + 1, context_length + 1)
        mask.fill_(float("-inf"))
        mask.triu_(1)

        self.decoder = Transformer(width=width, layers=layers, heads=heads, attn_mask=mask)
        self.ln_final = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        img_prefix = self.visual(images).unsqueeze(1)  # [N, 1, width]
        tok_emb = self.token_embedding(text_tokens[:, :-1])  # [N, L-1, width]
        seq = torch.cat([img_prefix, tok_emb], dim=1)
        seq = seq + self.positional_embedding[: seq.shape[1]].unsqueeze(0)

        hidden = self.decoder(seq.permute(1, 0, 2)).permute(1, 0, 2)
        logits = self.lm_head(self.ln_final(hidden))

        # Predict all text tokens conditioned on image prefix + preceding tokens
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            text_tokens.reshape(-1),
            ignore_index=0,
        )


# Reported zero-shot & linear-probe reference metrics from Radford et al. (2021)
PAPER_REFERENCE_METRICS: Dict[str, Dict[str, float]] = {
    "Table1_ZeroShot_ImageNet": {"VisualNGrams": 11.5, "CLIP": 76.2},
    "Table1_ZeroShot_aYahoo": {"VisualNGrams": 72.4, "CLIP": 98.4},
    "Table1_ZeroShot_SUN": {"VisualNGrams": 23.0, "CLIP": 58.5},
    "Fig7_ImageNet": {"ResNet101": 76.2, "ZeroShotCLIP": 76.2},
    "Fig7_ImageNetV2": {"ResNet101": 64.3, "ZeroShotCLIP": 70.1},
    "Fig7_ImageNetR": {"ResNet101": 37.7, "ZeroShotCLIP": 88.9},
    "Fig7_ObjectNet": {"ResNet101": 32.6, "ZeroShotCLIP": 72.3},
    "Fig7_ImageNetSketch": {"ResNet101": 25.2, "ZeroShotCLIP": 60.2},
    "Fig7_ImageNetA": {"ResNet101": 2.7, "ZeroShotCLIP": 77.1},
}
