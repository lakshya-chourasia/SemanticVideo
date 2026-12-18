"""
CLIP contrastive pre-training script faithful to Radford et al. (2021):
- Real JSONL/CSV (image, caption) DataLoader with WIT query balancing (Section 2.1)
- Random square crop from resized images as the sole image augmentation (Section 2.2)
- Joint from-scratch training with AdamW + cosine schedule (Section 2.2)
- Symmetric cross-entropy loss over N x N scaled cosine similarities (Figure 3)
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from clip import (
    ImageTextManifestDataset,
    SimpleTokenizer,
    SymmetricContrastiveLoss,
    build_clip,
    tokenize,
)


class SyntheticPairedDataset(Dataset):
    """
    Lightweight fallback dataset for `--smoke-test` when no manifest is passed.
    """

    def __init__(self, size: int = 32, image_resolution: int = 224):
        self.size = size
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(image_resolution, scale=(0.9, 1.0)),
        ])
        self.captions = [
            "Pepper the aussie pup",
            "a classic red vintage sports car",
            "aerial satellite view of agricultural fields",
            "a bunch of ripe yellow bananas",
        ]
        self.image_resolution = image_resolution

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img = torch.randn(3, self.image_resolution, self.image_resolution)
        img = self.transform(img)
        caption = self.captions[idx % len(self.captions)]
        return img, caption


def make_collate_fn(context_length: int, tokenizer: SimpleTokenizer):
    def collate_fn(batch: List[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        images = torch.stack([b[0] for b in batch], dim=0)
        texts = tokenize(
            [b[1] for b in batch],
            context_length=context_length,
            tokenizer=tokenizer,
        )
        return images, texts

    return collate_fn


def train(
    model_name: str,
    manifest_path: Optional[str],
    vocab_file: Optional[str],
    epochs: int,
    batch_size: int,
    lr: float,
    max_per_query: int,
    save_checkpoint: Optional[str],
    load_checkpoint: Optional[str],
    smoke_test: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_clip(model_name).to(device)
    if load_checkpoint:
        state = torch.load(load_checkpoint, map_location=device)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)

    tokenizer = (
        SimpleTokenizer.from_vocab_file(vocab_file)
        if vocab_file
        else SimpleTokenizer()
    )

    if manifest_path:
        dataset: Dataset = ImageTextManifestDataset(
            manifest_path=manifest_path,
            image_resolution=model.visual.input_resolution,
            max_per_query=max_per_query,
            is_train=True,
        )
    elif smoke_test:
        dataset = SyntheticPairedDataset(
            size=batch_size * 4,
            image_resolution=model.visual.input_resolution,
        )
    else:
        raise ValueError(
            "Provide `--manifest path/to/pairs.jsonl` (or `.csv`) for real training, "
            "or pass `--smoke-test` to run a synthetic verification pass."
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(model.context_length, tokenizer),
    )

    criterion = SymmetricContrastiveLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * len(loader), 1)
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for images, texts in loader:
            images, texts = images.to(device), texts.to(device)
            optimizer.zero_grad()

            logits_per_image, logits_per_text, _, _ = model(images, texts)
            loss = criterion(logits_per_image, logits_per_text)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(
            f"Epoch {epoch + 1}/{epochs} | Symmetric Loss: {avg_loss:.4f} | "
            f"exp(t): {model.logit_scale.exp().item():.2f}"
        )

    if save_checkpoint:
        out_path = Path(save_checkpoint)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
            },
            out_path,
        )
        print(f"Saved checkpoint to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CLIP from scratch")
    parser.add_argument("--model", type=str, default="ViT-B/32")
    parser.add_argument("--manifest", type=str, default=None, help="Path to JSONL or CSV (image, caption) pairs")
    parser.add_argument("--vocab-file", type=str, default=None, help="Path to BPE vocab .txt or .txt.gz")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-per-query", type=int, default=20000)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(
        model_name=args.model,
        manifest_path=args.manifest,
        vocab_file=args.vocab_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_per_query=args.max_per_query,
        save_checkpoint=args.save_checkpoint,
        load_checkpoint=args.load_checkpoint,
        smoke_test=args.smoke_test,
    )
