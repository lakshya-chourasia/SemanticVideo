"""
Image-Text dataset utilities matching Radford et al. (2021), Sections 2.1 & 2.2:
- Query-balanced pair sampling (WIT construction: up to 20,000 pairs per query)
- Real JSONL / CSV manifest DataLoader for (image_path, caption) pairs
- Random square crop from resized images as the sole training augmentation
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


CLIP_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def build_train_transform(image_resolution: int = 224) -> transforms.Compose:
    """
    Section 2.2: A random square crop from resized images is the only
    data augmentation used during CLIP pre-training.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_resolution,
            scale=(0.9, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD),
    ])


def build_eval_transform(image_resolution: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(
            image_resolution,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(image_resolution),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD),
    ])


def balance_query_pairs(
    records: Iterable[Dict[str, str]],
    max_per_query: int = 20000,
) -> List[Dict[str, str]]:
    """
    Section 2.1: Approximately class-balance web-scale (image, text) pairs
    by capping each search query at `max_per_query` examples (default 20,000).
    """
    counts: Dict[str, int] = defaultdict(int)
    balanced: List[Dict[str, str]] = []
    for row in records:
        query = row.get("query", "__default__")
        if counts[query] < max_per_query:
            counts[query] += 1
            balanced.append(row)
    return balanced


class ImageTextManifestDataset(Dataset):
    """
    Loads real (image_path, caption) pairs from a `.jsonl` or `.csv` manifest.
    Each JSONL line or CSV row must contain `image` (or `image_path`) and
    `caption` (or `text`), with an optional `query` key for WIT balancing.
    """

    def __init__(
        self,
        manifest_path: str,
        image_resolution: int = 224,
        root_dir: Optional[str] = None,
        max_per_query: Optional[int] = 20000,
        is_train: bool = True,
    ):
        path = Path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        self.root_dir = Path(root_dir) if root_dir else path.parent
        self.transform = (
            build_train_transform(image_resolution)
            if is_train
            else build_eval_transform(image_resolution)
        )

        raw_records: List[Dict[str, str]] = []
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        raw_records.append(json.loads(line))
        elif path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    raw_records.append(dict(row))
        else:
            raise ValueError("Manifest must be .jsonl or .csv")

        if max_per_query is not None:
            raw_records = balance_query_pairs(raw_records, max_per_query=max_per_query)

        self.samples: List[Tuple[Path, str]] = []
        for row in raw_records:
            img_rel = row.get("image") or row.get("image_path")
            caption = row.get("caption") or row.get("text")
            if img_rel and caption:
                img_path = Path(img_rel)
                if not img_path.is_absolute():
                    img_path = self.root_dir / img_path
                self.samples.append((img_path, caption))

        if not self.samples:
            raise ValueError(f"No valid (image, caption) pairs found in {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img_path, caption = self.samples[idx]
        with Image.open(img_path) as img:
            tensor = self.transform(img)
        return tensor, caption
