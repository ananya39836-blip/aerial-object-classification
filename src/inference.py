"""Reusable inference helpers for classification and YOLOv8 object detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from dataset import build_transforms
from models import build_model


def load_classifier(ckpt_path: str | Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a trained classification checkpoint and return (model, metadata)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    model, _ = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "arch": arch,
        "class_names": class_names,
        "normalize_mode": ckpt["normalize_mode"],
        "image_size": ckpt.get("image_size", 224),
        "best_val_f1": ckpt.get("best_val_f1"),
    }
    return model, meta


def predict_image(
    model: torch.nn.Module,
    meta: dict[str, Any],
    image: Image.Image,
) -> dict[str, Any]:
    """Run single-image classification and return label, confidence, and probabilities."""
    rgb = image.convert("RGB")
    tfm = build_transforms(
        split="test",
        normalize_mode=meta["normalize_mode"],
        image_size=meta["image_size"],
    )
    tensor = tfm(rgb).unsqueeze(0)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    class_names = meta["class_names"]
    prob_map = {name: round(float(p), 4) for name, p in zip(class_names, probs)}
    pred_idx = int(np.argmax(probs))
    return {
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": prob_map,
        "latency_ms": round(latency_ms, 2),
    }


def load_yolo_detector(weights_path: str | Path) -> YOLO:
    """Load a trained YOLOv8 detector."""
    return YOLO(str(weights_path))


def detect_objects(
    detector: YOLO,
    image: Image.Image,
    conf: float = 0.25,
    imgsz: int = 416,
) -> dict[str, Any]:
    """Run YOLOv8 detection on a PIL image and return annotated image + detections."""
    rgb = image.convert("RGB")
    t0 = time.perf_counter()
    results = detector.predict(source=rgb, conf=conf, imgsz=imgsz, device="cpu", verbose=False)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    res = results[0]
    annotated_bgr = res.plot()
    annotated_rgb = Image.fromarray(annotated_bgr[..., ::-1])

    detections: list[dict[str, Any]] = []
    counts = {"Bird": 0, "Drone": 0}
    names = res.names
    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls.item())
            label = str(names.get(cls_id, cls_id))
            # Normalize capitalization for display consistency
            display_label = "Bird" if label.lower() == "bird" else "Drone"
            counts[display_label] = counts.get(display_label, 0) + 1
            conf_val = float(box.conf.item())
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            detections.append({
                "label": display_label,
                "confidence": round(conf_val, 4),
                "bbox_xyxy": [x1, y1, x2, y2],
            })

    return {
        "annotated_image": annotated_rgb,
        "detections": detections,
        "counts": counts,
        "latency_ms": round(latency_ms, 2),
    }
