"""Classification model architectures: Custom CNN and Transfer Learning backbones."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """Custom Convolutional Neural Network for Bird vs. Drone classification."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15),
            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def set_backbone_trainable(model: nn.Module, arch: str, train_backbone: bool, last_n_blocks: int | None = None) -> None:
    """Freeze or partially unfreeze backbone layers for transfer learning."""
    if arch == "custom_cnn":
        for p in model.parameters():
            p.requires_grad = True
        return

    # Freeze everything first, then unfreeze classifier head
    for p in model.parameters():
        p.requires_grad = False

    if arch in ("mobilenet_v2", "efficientnet_b0"):
        for p in model.classifier.parameters():
            p.requires_grad = True
        if train_backbone:
            blocks = list(model.features.children())
            target = blocks if last_n_blocks is None else blocks[-last_n_blocks:]
            for blk in target:
                for p in blk.parameters():
                    p.requires_grad = True
    elif arch == "resnet50":
        for p in model.fc.parameters():
            p.requires_grad = True
        if train_backbone:
            layers = [model.layer1, model.layer2, model.layer3, model.layer4]
            target = layers if last_n_blocks is None else layers[-last_n_blocks:]
            for layer in target:
                for p in layer.parameters():
                    p.requires_grad = True


def build_model(
    arch: str,
    num_classes: int = 2,
    pretrained: bool = True,
) -> tuple[nn.Module, str]:
    """Build classification model and return (model, normalize_mode)."""
    if arch == "custom_cnn":
        return CustomCNN(num_classes=num_classes), "zero_one"

    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model, "imagenet"

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model, "imagenet"

    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model, "imagenet"

    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
