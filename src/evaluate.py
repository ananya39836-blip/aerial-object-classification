"""Evaluate trained classifiers on the held-out test set and compare performance."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dataset import create_dataloaders
from models import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "classification_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"


def evaluate_checkpoint(ckpt_path: Path) -> dict:
    """Evaluate a saved classifier checkpoint on the test split."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    normalize_mode = ckpt["normalize_mode"]
    image_size = ckpt.get("image_size", 224)
    class_names = ckpt["class_names"]

    model, _ = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loaders, _, _ = create_dataloaders(
        DATA_DIR,
        batch_size=32,
        normalize_mode=normalize_mode,
        num_workers=0,
        image_size=image_size,
    )
    test_loader = loaders["test"]

    all_preds: list[int] = []
    all_targets: list[int] = []
    all_probs: list[list[float]] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.tolist())
            all_probs.extend(probs.tolist())
    infer_time = time.perf_counter() - t0

    acc = float(accuracy_score(all_targets, all_preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds)
    cls_report = classification_report(
        all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    cls_report_text = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4, zero_division=0
    )

    # Save confusion matrix heatmap
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in class_names],
        yticklabels=[c.capitalize() for c in class_names],
        ax=ax,
    )
    ax.set_title(f"{arch} — Test Confusion Matrix (Acc={acc:.2%})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    cm_path = PLOTS_DIR / f"{arch}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    num_test = len(all_targets)
    return {
        "arch": arch,
        "checkpoint": str(ckpt_path),
        "class_names": class_names,
        "normalize_mode": normalize_mode,
        "total_params": int(ckpt.get("total_params", 0)),
        "training_time_sec": float(ckpt.get("training_time_sec", 0.0)),
        "best_epoch": int(ckpt.get("best_epoch", 0)),
        "best_val_f1": round(float(ckpt.get("best_val_f1", 0.0)), 4),
        "test_accuracy": round(acc, 4),
        "test_precision_macro": round(float(precision), 4),
        "test_recall_macro": round(float(recall), 4),
        "test_f1_macro": round(float(f1), 4),
        "inference_time_total_sec": round(infer_time, 3),
        "inference_ms_per_image": round(1000.0 * infer_time / max(1, num_test), 2),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_path),
        "classification_report": cls_report,
        "classification_report_text": cls_report_text,
    }


def plot_model_comparison(results: list[dict], out_path: Path) -> None:
    """Create side-by-side comparison bar charts across evaluated models."""
    archs = [r["arch"] for r in results]
    accs = [r["test_accuracy"] for r in results]
    f1s = [r["test_f1_macro"] for r in results]
    times = [r["training_time_sec"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    x = np.arange(len(archs))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, accs, w, label="Test Accuracy", color="#1b9e77")
    b2 = axes[0].bar(x + w / 2, f1s, w, label="Test Macro F1", color="#7570b3")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(archs)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Test Accuracy vs. Macro F1")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    b3 = axes[1].bar(archs, times, color="#d95f02", width=0.45)
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Training Time (CPU)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar in b3:
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}s", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Classification Model Comparison on Held-Out Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def write_comparison_report(results: list[dict], best: dict, yolo_metrics: dict | None) -> None:
    """Write a comprehensive markdown comparison report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Aerial Object Classification & Detection — Model Comparison Report",
        "",
        "## 1. Classification Model Comparison (Held-Out Test Set: 215 Images)",
        "",
        "| Model | Total Params | Train Time (s) | Val Best F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Latency (ms/img) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['arch']}` | {r['total_params']:,} | {r['training_time_sec']:.1f} | "
            f"{r['best_val_f1']:.4f} | **{r['test_accuracy']:.4f}** | {r['test_precision_macro']:.4f} | "
            f"{r['test_recall_macro']:.4f} | **{r['test_f1_macro']:.4f}** | {r['inference_ms_per_image']:.2f} |"
        )

    lines.extend([
        "",
        f"**Selected Best Classification Model for Deployment:** `{best['arch']}` "
        f"(Test Accuracy = `{best['test_accuracy']:.2%}`, Test Macro F1 = `{best['test_f1_macro']:.4f}`).",
        "",
        "## 2. Per-Model Classification Reports",
        "",
    ])
    for r in results:
        lines.extend([
            f"### `{r['arch']}`",
            "```text",
            r["classification_report_text"].strip(),
            "```",
            "",
        ])

    if yolo_metrics:
        vm = yolo_metrics.get("val_metrics", {})
        tm = yolo_metrics.get("test_metrics", {})
        lines.extend([
            "## 3. YOLOv8 Object Detection Results",
            "",
            f"- **Weights:** `{yolo_metrics.get('model')}` (imgsz={yolo_metrics.get('imgsz')}, epochs={yolo_metrics.get('epochs')})",
            f"- **Training Time:** {yolo_metrics.get('training_time_sec')}s",
            "",
            "| Split | Precision | Recall | mAP@50 | mAP@50-95 |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Validation (448 images) | {vm.get('precision', 0):.4f} | {vm.get('recall', 0):.4f} | {vm.get('mAP50', 0):.4f} | {vm.get('mAP50_95', 0):.4f} |",
            f"| Test (224 images) | {tm.get('precision', 0):.4f} | {tm.get('recall', 0):.4f} | {tm.get('mAP50', 0):.4f} | {tm.get('mAP50_95', 0):.4f} |",
            "",
        ])

    (REPORTS_DIR / "model_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ckpts = sorted(p for p in MODELS_DIR.glob("*_best.pt") if not p.name.startswith("yolov8") and p.name != "best_classifier.pt")
    if not ckpts:
        raise FileNotFoundError("No trained classification checkpoints found in models/.")

    results = [evaluate_checkpoint(p) for p in ckpts]
    results.sort(key=lambda r: (r["test_f1_macro"], r["test_accuracy"]), reverse=True)
    best = results[0]

    best_dst = MODELS_DIR / "best_classifier.pt"
    shutil.copy2(best["checkpoint"], best_dst)
    (MODELS_DIR / "best_model_meta.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    plot_model_comparison(results, PLOTS_DIR / "model_comparison.png")

    yolo_path = REPORTS_DIR / "yolo_metrics.json"
    yolo_metrics = json.loads(yolo_path.read_text(encoding="utf-8")) if yolo_path.exists() else None

    (REPORTS_DIR / "classification_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_comparison_report(results, best, yolo_metrics)

    print("Evaluation complete. Best classifier:", best["arch"], "Test Acc:", best["test_accuracy"], "Test F1:", best["test_f1_macro"])


if __name__ == "__main__":
    main()
