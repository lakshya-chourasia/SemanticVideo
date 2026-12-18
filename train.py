"""
Minimal CLIP contrastive pre-training loop faithful to Radford et al. (2021):
- Random square crop from resized images as the sole image augmentation (Section 2.2)
- Joint from-scratch training of image and text encoders (Section 2.2)
- Symmetric cross-entropy loss over N x N scaled cosine similarities (Figure 3)
"""

import argparse
from typing import List, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from clip import SymmetricContrastiveLoss, build_clip, tokenize


class SyntheticPairedDataset(Dataset):
    """
    Placeholder dataset emitting (image, text) pairs to verify end-to-end training.
    Replace with your WebImageText / image-caption DataLoader for real runs.
    """

    def __init__(self, size: int = 64, image_resolution: int = 224):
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


def collate_fn(batch: List[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
    images = torch.stack([b[0] for b in batch], dim=0)
    texts = tokenize([b[1] for b in batch])
    return images, texts


def train(model_name: str, epochs: int, batch_size: int, lr: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_clip(model_name).to(device)
    criterion = SymmetricContrastiveLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.2)

    dataset = SyntheticPairedDataset(size=batch_size * 4, image_resolution=model.visual.input_resolution)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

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

            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch + 1}/{epochs} | Symmetric Loss: {avg_loss:.4f} | exp(t): {model.logit_scale.exp().item():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CLIP from scratch")
    parser.add_argument("--model", type=str, default="ViT-B/32")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size, args.lr)
