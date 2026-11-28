"""YOLOv8 object detection training, validation, and sample inference script."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DET_DIR = PROJECT_ROOT / "data" / "object_detection_Dataset"
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def write_yolo_config(out_path: Path) -> Path:
    """Create a YOLOv8 data.yaml with explicit absolute dataset paths."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = (
        f"path: {DET_DIR.as_posix()}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: Bird\n"
        f"  1: Drone\n"
    )
    out_path.write_text(yaml_text, encoding="utf-8")
    return out_path


def train_yolo(
    epochs: int = 8,
    imgsz: int = 416,
    batch: int = 16,
    model_weights: str = "yolov8n.pt",
) -> dict:
    """Train YOLOv8 on the aerial object detection dataset and evaluate on test split."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = OUTPUTS_DIR / "yolo_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = write_yolo_config(CONFIGS_DIR / "yolo_data.yaml")
    runs_dir = OUTPUTS_DIR / "yolo_runs"

    model = YOLO(model_weights)
    t0 = time.perf_counter()
    train_results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        project=str(runs_dir),
        name="aerial_yolov8n",
        exist_ok=True,
        patience=5,
        verbose=True,
    )
    train_time = time.perf_counter() - t0

    best_weights_src = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_weights_src.exists():
        best_weights_src = Path(train_results.save_dir) / "weights" / "last.pt"

    best_weights_dst = MODELS_DIR / "yolov8n_best.pt"
    shutil.copy2(best_weights_src, best_weights_dst)

    best_model = YOLO(str(best_weights_dst))
    val_metrics = best_model.val(data=str(data_yaml), split="val", imgsz=imgsz, device="cpu", workers=0)
    test_metrics = best_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device="cpu", workers=0)

    # Save annotated sample predictions from test set
    test_imgs = sorted((DET_DIR / "test" / "images").glob("*.jpg"))[:8]
    if test_imgs:
        best_model.predict(
            source=[str(p) for p in test_imgs],
            imgsz=imgsz,
            conf=0.25,
            device="cpu",
            save=True,
            project=str(OUTPUTS_DIR),
            name="yolo_predictions",
            exist_ok=True,
        )

    def extract_box_metrics(res) -> dict:
        box = res.box
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
        }

    summary = {
        "model": model_weights,
        "weights_path": str(best_weights_dst),
        "epochs": epochs,
        "imgsz": imgsz,
        "training_time_sec": round(train_time, 2),
        "val_metrics": extract_box_metrics(val_metrics),
        "test_metrics": extract_box_metrics(test_metrics),
    }
    (REPORTS_DIR / "yolo_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Aerial Object Detection dataset.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    args = parser.parse_args()
    train_yolo(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, model_weights=args.weights)


if __name__ == "__main__":
    main()
