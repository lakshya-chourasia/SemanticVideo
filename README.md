# CLIP (Contrastive Language-Image Pre-training)

Clean PyTorch implementation of **Learning Transferable Visual Models From Natural Language Supervision** (Radford et al., ICML 2021), matching the architecture, contrastive training objective, and zero-shot classifier synthesis described in `docs/radford21a_2a495296.pdf`.

## Repository Structure

- `clip/model.py` — Dual-encoder `CLIP` architecture (`ModifiedResNet` with ResNet-D stem, antialiased blur pooling, and QKV `AttentionPool2d`; `VisionTransformer` with pre-transformer `LayerNorm`; 12-layer causal `Transformer` text encoder with `[EOS]` projection; learned log-temperature `logit_scale`; and all 9 model configurations `RN50`–`RN50x64` & `ViT-B/32`–`ViT-L/14@336px`).
- `clip/loss.py` — Exact Figure 3 `SymmetricContrastiveLoss` (`(CE(logits, labels, dim=0) + CE(logits, labels, dim=1)) / 2`).
- `clip/tokenizer.py` — Lower-cased BPE tokenizer bracketing text with `<|startoftext|>` and `<|endoftext|>` at `context_length=77`.
- `clip/zero_shot.py` — Zero-shot classifier synthesis (`build_zeroshot_classifier`) and inference (`predict_zeroshot`) supporting single or ensembled prompt templates.
- `train.py` — Contrastive training script using `RandomResizedCrop` and `AdamW`.

## Quick Start

```bash
pip install -r requirements.txt
python train.py --model ViT-B/32 --epochs 2 --batch-size 8
```

### Zero-Shot Classification Example

```python
import torch
from clip import build_clip, build_zeroshot_classifier, predict_zeroshot

model = build_clip("ViT-B/32")
weights = build_zeroshot_classifier(
    model,
    classnames=["plane", "car", "dog", "bird"],
    templates=["A photo of a {}."],
)
images = torch.randn(1, 3, 224, 224)
logits, probs = predict_zeroshot(model, images, weights)
```
