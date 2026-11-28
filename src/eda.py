"""Exploratory Data Analysis (EDA) for Aerial Object Classification & Detection datasets."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLS_DIR = PROJECT_ROOT / "data" / "classification_dataset"
DET_DIR = PROJECT_ROOT / "data" / "object_detection_Dataset"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"


def inspect_classification_dataset() -> dict:
    """Inspect image counts, resolutions, color modes, and integrity across splits."""
    splits = ["train", "valid", "test"]
    classes = ["bird", "drone"]
    counts: dict[str, dict[str, int]] = {}
    widths, heights, modes = [], [], Counter()
    corrupt_files: list[str] = []
    sample_paths: dict[str, list[Path]] = {c: [] for c in classes}

    for split in splits:
        counts[split] = {}
        for cls in classes:
            cls_path = CLS_DIR / split / cls
            files = sorted(
                p for p in cls_path.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            counts[split][cls] = len(files)
            for idx, img_path in enumerate(files):
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                    with Image.open(img_path) as im:
                        w, h = im.size
                        widths.append(w)
                        heights.append(h)
                        modes[im.mode] += 1
                    if split == "train" and len(sample_paths[cls]) < 4:
                        sample_paths[cls].append(img_path)
                except Exception as exc:  # pragma: no cover - defensive check
                    corrupt_files.append(f"{img_path}: {exc}")

    total_bird = sum(counts[s]["bird"] for s in splits)
    total_drone = sum(counts[s]["drone"] for s in splits)
    total = total_bird + total_drone

    summary = {
        "counts": counts,
        "totals_by_split": {s: sum(counts[s].values()) for s in splits},
        "totals_by_class": {"bird": total_bird, "drone": total_drone, "all": total},
        "class_balance_pct": {
            "bird": round(100.0 * total_bird / total, 2) if total else 0.0,
            "drone": round(100.0 * total_drone / total, 2) if total else 0.0,
        },
        "image_modes": dict(modes),
        "width_stats": {
            "min": int(np.min(widths)),
            "median": int(np.median(widths)),
            "mean": round(float(np.mean(widths)), 1),
            "max": int(np.max(widths)),
        },
        "height_stats": {
            "min": int(np.min(heights)),
            "median": int(np.median(heights)),
            "mean": round(float(np.mean(heights)), 1),
            "max": int(np.max(heights)),
        },
        "corrupt_files": corrupt_files,
        "sample_paths": {k: [str(p) for p in v] for k, v in sample_paths.items()},
    }
    return summary


def inspect_detection_dataset() -> dict:
    """Inspect YOLOv8 object detection splits, label boxes, and class counts."""
    splits = ["train", "valid", "test"]
    class_names = {0: "Bird", 1: "drone"}
    split_stats: dict[str, dict] = {}
    sample_annotated: list[tuple[Path, Path]] = []

    for split in splits:
        img_dir = DET_DIR / split / "images"
        lbl_dir = DET_DIR / split / "labels"
        images = sorted(p for p in img_dir.iterdir() if p.is_file())
        labels = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix == ".txt")
        box_counts = Counter()
        empty_labels = 0
        invalid_boxes = 0

        for lbl_path in labels:
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    invalid_boxes += 1
                    continue
                cls_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
                if any(c < 0.0 or c > 1.0 for c in coords):
                    invalid_boxes += 1
                box_counts[class_names.get(cls_id, str(cls_id))] += 1

        if split == "valid" and not sample_annotated:
            for img_p in images[:20]:
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                if lbl_p.exists() and lbl_p.read_text(encoding="utf-8").strip():
                    sample_annotated.append((img_p, lbl_p))
                    if len(sample_annotated) >= 4:
                        break

        split_stats[split] = {
            "num_images": len(images),
            "num_labels": len(labels),
            "boxes_by_class": dict(box_counts),
            "empty_label_files": empty_labels,
            "invalid_boxes": invalid_boxes,
        }

    return {
        "splits": split_stats,
        "sample_annotated": [(str(i), str(l)) for i, l in sample_annotated],
    }


def plot_eda(cls_summary: dict, det_summary: dict) -> None:
    """Generate EDA visualizations: class distribution, sample classification grid, and GT boxes."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution across splits
    splits = ["train", "valid", "test"]
    bird_counts = [cls_summary["counts"][s]["bird"] for s in splits]
    drone_counts = [cls_summary["counts"][s]["drone"] for s in splits]

    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width / 2, bird_counts, width, label="Bird", color="#2b8cbe")
    b2 = ax.bar(x + width / 2, drone_counts, width, label="Drone", color="#e34a33")
    ax.set_title("Classification Dataset Distribution by Split & Class", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel("Number of Images")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Sample images grid (4 Birds, 4 Drones)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for row, cls in enumerate(["bird", "drone"]):
        for col in range(4):
            ax = axes[row, col]
            p = cls_summary["sample_paths"][cls][col]
            with Image.open(p) as im:
                ax.imshow(im.convert("RGB"))
                w, h = im.size
            ax.set_title(f"{cls.capitalize()} ({w}x{h})", fontsize=10)
            ax.axis("off")
    plt.suptitle("Sample Training Images: Bird vs. Drone", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_sample_images.png", dpi=150)
    plt.close(fig)

    # 3. Sample YOLOv8 ground-truth bounding boxes
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    colors = {0: "#00c853", 1: "#ff3d00"}
    names = {0: "Bird", 1: "Drone"}
    for ax, (img_p, lbl_p) in zip(axes, det_summary["sample_annotated"]):
        with Image.open(img_p) as im:
            im_rgb = im.convert("RGB").copy()
        w, h = im_rgb.size
        draw = ImageDraw.Draw(im_rgb)
        for ln in Path(lbl_p).read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            x1 = (xc - bw / 2) * w
            y1 = (yc - bh / 2) * h
            x2 = (xc + bw / 2) * w
            y2 = (yc + bh / 2) * h
            color = colors.get(cid, "#ffff00")
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 3, max(0, y1 - 12)), names.get(cid, str(cid)), fill=color)
        ax.imshow(im_rgb)
        ax.set_title(Path(img_p).name[:22], fontsize=8)
        ax.axis("off")
    plt.suptitle("Sample YOLOv8 Ground-Truth Bounding Boxes (Validation Split)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "eda_yolo_ground_truth.png", dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cls_summary = inspect_classification_dataset()
    det_summary = inspect_detection_dataset()
    plot_eda(cls_summary, det_summary)

    full_summary = {
        "classification_dataset": cls_summary,
        "object_detection_dataset": det_summary,
    }
    out_path = REPORTS_DIR / "eda_summary.json"
    out_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(json.dumps(full_summary, indent=2))


if __name__ == "__main__":
    main()
