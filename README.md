# CLIP (Contrastive Language-Image Pre-training)

Complete PyTorch implementation of **Learning Transferable Visual Models From Natural Language Supervision** (Radford et al., ICML 2021), matching the architecture, ablation baselines, contrastive training objective, dataset balancing, zero-shot transfer, linear probes, and audit methods described in `docs/radford21a_2a495296.pdf`.

## Repository Structure

- `clip/model.py` — Dual-encoder `CLIP` architecture (`ModifiedResNet` with ResNet-D stem, antialiased blur pooling, and QKV `AttentionPool2d`; `VisionTransformer` with pre-transformer `LayerNorm`; 12-layer causal `Transformer` text encoder with `[EOS]` projection; Section 2.3 weight initialization; learned log-temperature `logit_scale`; and all 9 model configurations `RN50`–`RN50x64` & `ViT-B/32`–`ViT-L/14@336px`).
- `clip/loss.py` — Figure 3 `SymmetricContrastiveLoss` (`(CE(logits, labels, dim=0) + CE(logits, labels, dim=1)) / 2`).
- `clip/baselines.py` — Section 2.2 ablation baselines (`BoWPredictionBaseline` and `CaptionLanguageModelBaseline`) plus `PAPER_REFERENCE_METRICS`.
- `clip/tokenizer.py` — Lower-cased BPE tokenizer bracketing text with `[SOS]` and `[EOS]` at `context_length=77`, including `load_bpe_merges`, `download_bpe_vocab`, and `train_bpe_merges` for learning BPE vocabularies directly from a corpus.
- `clip/dataset.py` — `ImageTextManifestDataset` (JSONL/CSV image–caption loader), Section 2.1 `balance_query_pairs` (`max_per_query=20000`), and Section 2.2 `RandomResizedCrop` training transforms.
- `clip/prompts.py` — Zero-shot prompt templates (`STANDARD_PROMPT`, `ENSEMBLE_TEMPLATES`, `DOMAIN_TEMPLATES`) and the `DATASET_SUITE_27` benchmark list.
- `clip/zero_shot.py` — Zero-shot classifier synthesis (`build_zeroshot_classifier`) and inference (`predict_zeroshot`) supporting single or multi-template prompt ensembling.
- `clip/hub.py` — Checkpoint serialization (`save_checkpoint`, `load_checkpoint`) and pretrained weight hub (`available_models`, `download_pretrained_weights`).
- `data/sample_manifest.jsonl` — Ready-to-run sample `(image, caption, query)` manifest with RGB PNGs in `data/images/`.
- `train.py` — From-scratch pre-training loop with `AdamW`, cosine LR decay, checkpointing, and `--manifest` / `--smoke-test` modes.
- `eval_suite.py` — Zero-shot top-1/top-5 evaluation, few-shot & full-shot L-BFGS linear probes (`fit_linear_probe`), distribution-shift robustness metrics, perceptual-hash data overlap auditing (`audit_data_overlap`), and class-design bias auditing (`audit_class_design_bias`).
- `tests/test_clip.py` — Unit tests covering every module.

## Quick Start

```bash
pip install -r clip/requirements.txt

# Run training on the bundled sample manifest (or point --manifest to your own JSONL/CSV)
python train.py --model ViT-B/32 --manifest data/sample_manifest.jsonl --epochs 2 --batch-size 4 --save-checkpoint checkpoints/clip.pt

# Run evaluation self-check and unit tests
python eval_suite.py --model ViT-B/32
python -m unittest discover -s tests
```
