"""
Evaluation and audit suite for CLIP covering Sections 3 - 5 of Radford et al. (2021):
1. Zero-shot classification evaluation (top-1 and top-5 accuracy)
2. Few-shot / full-shot linear probe evaluation on frozen image features (L-BFGS)
3. Distribution shift & logit-transformed effective robustness comparison
4. Data overlap de-duplication auditor (perceptual image hash)
5. Class-design bias & label sensitivity audit
"""

import argparse
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from clip import (
    CLIP,
    build_clip,
    build_zeroshot_classifier,
    predict_zeroshot,
)


@torch.no_grad()
def evaluate_zeroshot(
    model: CLIP,
    loader: DataLoader,
    classnames: Sequence[str],
    templates: Sequence[str] = ("a photo of a {}.",),
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    Evaluates zero-shot top-1 and top-5 accuracy on a labeled image DataLoader.
    """
    model.eval()
    weights = build_zeroshot_classifier(
        model, classnames=classnames, templates=templates, device=device
    )

    total = 0
    top1_correct = 0
    top5_correct = 0
    k = min(5, len(classnames))

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits, _ = predict_zeroshot(model, images, weights)

        preds_top1 = logits.argmax(dim=-1)
        top1_correct += int((preds_top1 == labels).sum().item())

        _, preds_topk = logits.topk(k, dim=-1)
        top5_correct += int((preds_topk == labels.unsqueeze(1)).any(dim=1).sum().item())
        total += labels.shape[0]

    return {
        "top1_accuracy": (top1_correct / max(total, 1)) * 100.0,
        "top5_accuracy": (top5_correct / max(total, 1)) * 100.0,
        "samples": float(total),
    }


@torch.no_grad()
def extract_image_features(
    model: CLIP,
    loader: DataLoader,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts frozen image encoder features for linear probe evaluation (Section 3.3).
    """
    model.eval()
    feats: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    for images, labels in loader:
        images = images.to(device)
        features = F.normalize(model.encode_image(images), dim=-1)
        feats.append(features.cpu())
        targets.append(labels.cpu())
    return torch.cat(feats, dim=0), torch.cat(targets, dim=0)


def sample_few_shot_indices(
    labels: torch.Tensor,
    shots_per_class: int,
    seed: int = 42,
) -> torch.Tensor:
    """
    Samples `shots_per_class` examples per class for few-shot linear probes (Figure 5).
    """
    rng = np.random.default_rng(seed)
    chosen: List[int] = []
    for cls_id in labels.unique(sorted=True).tolist():
        cls_indices = (labels == cls_id).nonzero(as_tuple=True)[0].numpy()
        count = min(shots_per_class, len(cls_indices))
        picked = rng.choice(cls_indices, size=count, replace=False)
        chosen.extend(picked.tolist())
    return torch.tensor(chosen, dtype=torch.long)


def fit_linear_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    l2_reg: float = 1e-3,
    max_iter: int = 100,
) -> float:
    """
    Fits an L2-regularized multinomial logistic regression classifier on frozen
    CLIP features using L-BFGS, matching the linear probe protocol (Section 3.3).
    """
    classifier = nn.Linear(train_features.shape[1], num_classes)
    optimizer = torch.optim.LBFGS(
        classifier.parameters(), lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = classifier(train_features)
        ce_loss = F.cross_entropy(logits, train_labels)
        reg_loss = 0.5 * l2_reg * (classifier.weight ** 2).sum()
        loss = ce_loss + reg_loss
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        test_preds = classifier(test_features).argmax(dim=-1)
        accuracy = (test_preds == test_labels).float().mean().item() * 100.0
    return accuracy


def logit_transform(acc_pct: float) -> float:
    p = np.clip(acc_pct / 100.0, 1e-4, 1.0 - 1e-4)
    return float(np.log(p / (1.0 - p)))


def evaluate_distribution_shift(
    in_dist_acc: float,
    shift_accs: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """
    Computes raw retention and logit-transformed robustness delta across
    natural distribution shift benchmarks (Section 3.4 & Figure 7).
    """
    in_logit = logit_transform(in_dist_acc)
    summary: Dict[str, Dict[str, float]] = {}
    for name, ood_acc in shift_accs.items():
        summary[name] = {
            "accuracy": ood_acc,
            "raw_gap": ood_acc - in_dist_acc,
            "logit_delta": logit_transform(ood_acc) - in_logit,
        }
    return summary


def compute_average_hash(image_path: str, hash_size: int = 8) -> str:
    """
    Computes a compact grayscale average perceptual hash for de-duplication auditing.
    """
    with Image.open(image_path) as img:
        resized = img.convert("L").resize(
            (hash_size, hash_size), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(resized, dtype=np.float32)
    mean_val = pixels.mean()
    bits = (pixels >= mean_val).flatten()
    return "".join("1" if b else "0" for b in bits)


def audit_data_overlap(
    train_image_paths: Iterable[str],
    eval_image_paths: Sequence[str],
) -> Dict[str, float]:
    """
    Estimates perceptual image overlap between pre-training and downstream
    evaluation splits (Section 4).
    """
    train_hashes = {compute_average_hash(p) for p in train_image_paths}
    eval_hashes = [compute_average_hash(p) for p in eval_image_paths]
    duplicates = sum(1 for h in eval_hashes if h in train_hashes)
    total = len(eval_hashes)
    return {
        "eval_total": float(total),
        "detected_overlaps": float(duplicates),
        "overlap_percent": (duplicates / max(total, 1)) * 100.0,
    }


@torch.no_grad()
def audit_class_design_bias(
    model: CLIP,
    images: torch.Tensor,
    base_labels: Sequence[str],
    expanded_labels: Sequence[str],
    target_group_labels: Sequence[str],
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    Compares how adding or omitting descriptive classes shifts misclassification
    into sensitive target categories (Section 5 class-design audit).
    """
    w_base = build_zeroshot_classifier(model, base_labels, device=device)
    w_exp = build_zeroshot_classifier(model, expanded_labels, device=device)

    _, probs_base = predict_zeroshot(model, images.to(device), w_base)
    _, probs_exp = predict_zeroshot(model, images.to(device), w_exp)

    pred_base = [base_labels[i] for i in probs_base.argmax(dim=-1).tolist()]
    pred_exp = [expanded_labels[i] for i in probs_exp.argmax(dim=-1).tolist()]

    target_set = set(target_group_labels)
    rate_base = sum(1 for p in pred_base if p in target_set) / max(len(pred_base), 1)
    rate_exp = sum(1 for p in pred_exp if p in target_set) / max(len(pred_exp), 1)

    return {
        "base_target_rate_pct": rate_base * 100.0,
        "expanded_target_rate_pct": rate_exp * 100.0,
        "delta_pct": (rate_exp - rate_base) * 100.0,
    }


def run_self_check(model_name: str = "ViT-B/32") -> None:
    device = torch.device("cpu")
    model = build_clip(model_name).to(device)

    # Synthetic linear probe check (16-shot vs 4-shot)
    train_feats = F.normalize(torch.randn(80, model.visual.output_dim), dim=-1)
    train_labels = torch.arange(5).repeat_interleave(16)
    test_feats = F.normalize(torch.randn(25, model.visual.output_dim), dim=-1)
    test_labels = torch.arange(5).repeat_interleave(5)

    idx_4 = sample_few_shot_indices(train_labels, shots_per_class=4)
    acc_4 = fit_linear_probe(
        train_feats[idx_4], train_labels[idx_4], test_feats, test_labels, num_classes=5
    )
    acc_16 = fit_linear_probe(
        train_feats, train_labels, test_feats, test_labels, num_classes=5
    )
    print(f"Linear Probe Self-Check | 4-shot: {acc_4:.1f}% | 16-shot: {acc_16:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLIP Evaluation & Audit Suite")
    parser.add_argument("--model", type=str, default="ViT-B/32")
    args = parser.parse_args()
    run_self_check(args.model)
