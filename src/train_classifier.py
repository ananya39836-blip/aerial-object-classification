"""Training pipeline for Custom CNN and Transfer Learning classifiers."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from dataset import CLASS_NAMES, IMAGE_SIZE, create_dataloaders
from models import build_model, count_parameters, set_backbone_trainable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "classification_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> dict[str, float]:
    """Run one training or evaluation epoch and return loss and classification metrics."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    acc = float(accuracy_score(all_targets, all_preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def plot_training_curves(history: list[dict], arch: str, out_path: Path) -> None:
    """Save accuracy and loss training curves."""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s")
    axes[0].set_title(f"{arch} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="Train Acc", marker="o")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Val Acc", marker="s")
    axes[1].plot(epochs, [h["val_f1"] for h in history], label="Val F1", linestyle="--")
    axes[1].set_title(f"{arch} — Accuracy & F1 Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_classifier(
    arch: str,
    epochs: int = 10,
    fine_tune_epochs: int = 4,
    batch_size: int = 32,
    lr: float = 1e-3,
    fine_tune_lr: float = 1e-4,
    patience: int = 4,
    seed: int = 42,
    num_threads: int = 8,
) -> dict:
    """Train a classifier with ModelCheckpoint and EarlyStopping."""
    set_seed(seed)
    torch.set_num_threads(num_threads)
    device = torch.device("cpu")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model, normalize_mode = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=True)
    model = model.to(device)

    loaders, datasets_map, class_weights = create_dataloaders(
        DATA_DIR,
        batch_size=batch_size,
        normalize_mode=normalize_mode,
        num_workers=0,
        image_size=IMAGE_SIZE,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    history: list[dict] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    no_improve = 0

    start_time = time.perf_counter()

    # Stage 1: train full CustomCNN OR frozen-backbone head for transfer learning
    if arch == "custom_cnn":
        set_backbone_trainable(model, arch, train_backbone=True)
        stage1_epochs = epochs
        stage2_epochs = 0
    else:
        set_backbone_trainable(model, arch, train_backbone=False)
        stage1_epochs = max(1, epochs - fine_tune_epochs)
        stage2_epochs = fine_tune_epochs

    param_counts = count_parameters(model)
    print(f"[{arch}] Starting Stage 1 ({stage1_epochs} epochs) | params={param_counts} | norm={normalize_mode}")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    global_epoch = 0
    for _ in range(stage1_epochs):
        global_epoch += 1
        ep_t0 = time.perf_counter()
        train_m = run_epoch(model, loaders["train"], criterion, optimizer, device)
        val_m = run_epoch(model, loaders["valid"], criterion, None, device)
        ep_sec = time.perf_counter() - ep_t0
        scheduler.step(val_m["f1"])

        row = {
            "epoch": global_epoch,
            "stage": "head_or_full",
            "train_loss": round(train_m["loss"], 4),
            "train_acc": round(train_m["accuracy"], 4),
            "val_loss": round(val_m["loss"], 4),
            "val_acc": round(val_m["accuracy"], 4),
            "val_precision": round(val_m["precision"], 4),
            "val_recall": round(val_m["recall"], 4),
            "val_f1": round(val_m["f1"], 4),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"[{arch}] Ep {global_epoch:02d} ({ep_sec:.1f}s) | "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_acc']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.4f} val_f1={row['val_f1']:.4f}"
        )

        improved = (val_m["f1"] > best_val_f1 + 1e-4) or (
            abs(val_m["f1"] - best_val_f1) <= 1e-4 and val_m["loss"] < best_val_loss
        )
        if improved:
            best_val_f1 = val_m["f1"]
            best_val_loss = val_m["loss"]
            best_epoch = global_epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if arch == "custom_cnn" and no_improve >= patience:
                print(f"[{arch}] EarlyStopping triggered at epoch {global_epoch}")
                break

    # Stage 2: Fine-tune top backbone layers for transfer learning models
    if stage2_epochs > 0:
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
        set_backbone_trainable(model, arch, train_backbone=True, last_n_blocks=4 if arch != "resnet50" else 2)
        param_counts_ft = count_parameters(model)
        print(f"[{arch}] Starting Stage 2 fine-tuning ({stage2_epochs} epochs) | trainable={param_counts_ft['trainable']:,}")
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=fine_tune_lr,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs)
        no_improve = 0
        for _ in range(stage2_epochs):
            global_epoch += 1
            ep_t0 = time.perf_counter()
            train_m = run_epoch(model, loaders["train"], criterion, optimizer, device)
            val_m = run_epoch(model, loaders["valid"], criterion, None, device)
            ep_sec = time.perf_counter() - ep_t0
            scheduler.step()

            row = {
                "epoch": global_epoch,
                "stage": "fine_tune",
                "train_loss": round(train_m["loss"], 4),
                "train_acc": round(train_m["accuracy"], 4),
                "val_loss": round(val_m["loss"], 4),
                "val_acc": round(val_m["accuracy"], 4),
                "val_precision": round(val_m["precision"], 4),
                "val_recall": round(val_m["recall"], 4),
                "val_f1": round(val_m["f1"], 4),
                "epoch_sec": round(ep_sec, 2),
            }
            history.append(row)
            print(
                f"[{arch}] Ep {global_epoch:02d} (FT, {ep_sec:.1f}s) | "
                f"train_loss={row['train_loss']:.4f} train_acc={row['train_acc']:.4f} | "
                f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.4f} val_f1={row['val_f1']:.4f}"
            )

            improved = (val_m["f1"] > best_val_f1 + 1e-4) or (
                abs(val_m["f1"] - best_val_f1) <= 1e-4 and val_m["loss"] < best_val_loss
            )
            if improved:
                best_val_f1 = val_m["f1"]
                best_val_loss = val_m["loss"]
                best_epoch = global_epoch
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"[{arch}] EarlyStopping triggered in Stage 2 at epoch {global_epoch}")
                    break

    total_time = time.perf_counter() - start_time
    ckpt_path = MODELS_DIR / f"{arch}_best.pt"
    torch.save(
        {
            "arch": arch,
            "class_names": datasets_map["train"].classes,
            "normalize_mode": normalize_mode,
            "image_size": IMAGE_SIZE,
            "best_epoch": best_epoch,
            "best_val_f1": float(best_val_f1),
            "best_val_loss": float(best_val_loss),
            "training_time_sec": round(total_time, 2),
            "total_params": param_counts["total"],
            "model_state_dict": best_state_dict,
            "history": history,
        },
        ckpt_path,
    )

    plot_path = PLOTS_DIR / f"{arch}_training_curves.png"
    plot_training_curves(history, arch, plot_path)

    summary = {
        "arch": arch,
        "checkpoint": str(ckpt_path),
        "plot": str(plot_path),
        "best_epoch": best_epoch,
        "best_val_f1": round(float(best_val_f1), 4),
        "best_val_loss": round(float(best_val_loss), 4),
        "training_time_sec": round(total_time, 2),
        "total_params": param_counts["total"],
        "epochs_completed": len(history),
    }
    (REPORTS_DIR / f"{arch}_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{arch}] Finished in {total_time:.1f}s | Best Val F1={best_val_f1:.4f} (epoch {best_epoch}) -> {ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bird vs Drone image classifier.")
    parser.add_argument("--arch", type=str, required=True, choices=["custom_cnn", "mobilenet_v2", "efficientnet_b0", "resnet50"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_classifier(
        arch=args.arch,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
