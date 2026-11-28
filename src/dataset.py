"""Dataset loading, preprocessing, and data augmentation for Aerial Object Classification."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_SIZE = 224
CLASS_NAMES = ["bird", "drone"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NormalizeMode = Literal["zero_one", "imagenet"]


def build_transforms(
    split: Literal["train", "valid", "test"],
    normalize_mode: NormalizeMode = "zero_one",
    image_size: int = IMAGE_SIZE,
) -> transforms.Compose:
    """Build torchvision transform pipeline for train/valid/test splits.

    Pixel values are scaled to [0, 1] via ToTensor(). Pretrained transfer-learning
    backbones additionally apply ImageNet channel standardization.
    """
    ops: list = []
    if split == "train":
        ops.extend([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ])
    else:
        ops.append(transforms.Resize((image_size, image_size)))

    ops.append(transforms.ToTensor())
    if normalize_mode == "imagenet":
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return transforms.Compose(ops)


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    normalize_mode: NormalizeMode = "zero_one",
    num_workers: int = 0,
    image_size: int = IMAGE_SIZE,
) -> tuple[dict[str, DataLoader], dict[str, datasets.ImageFolder], torch.Tensor]:
    """Create train/valid/test DataLoaders and balanced class weights."""
    data_root = Path(data_dir)
    datasets_map: dict[str, datasets.ImageFolder] = {}
    loaders: dict[str, DataLoader] = {}

    for split in ("train", "valid", "test"):
        tfms = build_transforms(split, normalize_mode=normalize_mode, image_size=image_size)
        ds = datasets.ImageFolder(root=str(data_root / split), transform=tfms)
        datasets_map[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=False,
        )

    train_targets = datasets_map["train"].targets
    counts = Counter(train_targets)
    total = len(train_targets)
    num_classes = len(datasets_map["train"].classes)
    weights = torch.tensor(
        [total / (num_classes * counts[i]) for i in range(num_classes)],
        dtype=torch.float32,
    )
    return loaders, datasets_map, weights
