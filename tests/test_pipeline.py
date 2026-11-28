"""Unit and integration tests for the Aerial Object Classification & Detection pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import IMAGE_SIZE, build_transforms, create_dataloaders
from inference import detect_objects, load_classifier, load_yolo_detector, predict_image
from models import build_model


def test_transforms_output_range_and_shape() -> None:
    img = Image.new("RGB", (416, 416), color=(120, 180, 200))
    tfm_zero_one = build_transforms("test", normalize_mode="zero_one", image_size=IMAGE_SIZE)
    t0 = tfm_zero_one(img)
    assert t0.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert 0.0 <= float(t0.min()) <= float(t0.max()) <= 1.0

    tfm_train = build_transforms("train", normalize_mode="imagenet", image_size=IMAGE_SIZE)
    t1 = tfm_train(img)
    assert t1.shape == (3, IMAGE_SIZE, IMAGE_SIZE)


@pytest.mark.parametrize("arch", ["custom_cnn", "mobilenet_v2", "efficientnet_b0"])
def test_model_forward_shapes(arch: str) -> None:
    model, _ = build_model(arch=arch, num_classes=2, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 2)


def test_dataloaders_load_dataset_counts() -> None:
    data_dir = PROJECT_ROOT / "data" / "classification_dataset"
    if not data_dir.exists():
        pytest.skip("classification_dataset not present")
    loaders, ds_map, weights = create_dataloaders(data_dir, batch_size=16, normalize_mode="zero_one")
    assert len(ds_map["train"]) == 2662
    assert len(ds_map["valid"]) == 442
    assert len(ds_map["test"]) == 215
    assert ds_map["train"].classes == ["bird", "drone"]
    assert weights.shape == (2,)
    imgs, labels = next(iter(loaders["test"]))
    assert imgs.shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert labels.shape[0] == imgs.shape[0]


def test_best_classifier_checkpoint_inference() -> None:
    ckpt_path = PROJECT_ROOT / "models" / "best_classifier.pt"
    if not ckpt_path.exists():
        pytest.skip("best_classifier.pt not trained yet")
    model, meta = load_classifier(ckpt_path)
    sample_img = next((PROJECT_ROOT / "data" / "classification_dataset" / "test" / "bird").glob("*.jpg"))
    with Image.open(sample_img) as im:
        res = predict_image(model, meta, im)
    assert res["predicted_class"] in {"bird", "drone"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-2


def test_yolo_checkpoint_inference() -> None:
    yolo_path = PROJECT_ROOT / "models" / "yolov8n_best.pt"
    if not yolo_path.exists():
        pytest.skip("yolov8n_best.pt not trained yet")
    detector = load_yolo_detector(yolo_path)
    sample_img = next((PROJECT_ROOT / "data" / "object_detection_Dataset" / "test" / "images").glob("*.jpg"))
    with Image.open(sample_img) as im:
        res = detect_objects(detector, im, conf=0.25)
    assert "annotated_image" in res
    assert isinstance(res["detections"], list)
    assert set(res["counts"].keys()) == {"Bird", "Drone"}
