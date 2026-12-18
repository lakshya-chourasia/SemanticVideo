"""
Zero-shot classifier synthesis and inference (Sections 2.5 & 3.1, Figure 1).
"""

from typing import Sequence, Tuple
import torch
import torch.nn.functional as F
from .model import CLIP
from .tokenizer import tokenize


DEFAULT_TEMPLATES = (
    "a photo of a {}.",
)


@torch.no_grad()
def build_zeroshot_classifier(
    model: CLIP,
    classnames: Sequence[str],
    templates: Sequence[str] = DEFAULT_TEMPLATES,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Synthesizes a zero-shot linear classifier weight matrix [embed_dim, num_classes]
    by embedding each class across prompt templates and averaging L2-normalized vectors.
    """
    model.eval()
    zeroshot_weights = []
    for classname in classnames:
        prompts = [template.format(classname) for template in templates]
        tokens = tokenize(prompts, context_length=model.context_length).to(device)
        class_embeddings = model.encode_text(tokens)
        class_embeddings = F.normalize(class_embeddings, dim=-1)
        class_embedding = class_embeddings.mean(dim=0)
        class_embedding = F.normalize(class_embedding, dim=-1)
        zeroshot_weights.append(class_embedding)

    return torch.stack(zeroshot_weights, dim=1)


@torch.no_grad()
def predict_zeroshot(
    model: CLIP,
    images: torch.Tensor,
    zeroshot_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes zero-shot class logits and softmax probabilities for input images.
    """
    model.eval()
    image_features = F.normalize(model.encode_image(images), dim=-1)
    logit_scale = model.logit_scale.clamp(max=4.60517).exp()
    logits = logit_scale * (image_features @ zeroshot_weights)
    probs = logits.softmax(dim=-1)
    return logits, probs
