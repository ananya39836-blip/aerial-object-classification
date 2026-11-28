"""Streamlit web application for Aerial Object Classification & Detection (Bird vs. Drone)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import detect_objects, load_classifier, load_yolo_detector, predict_image

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
YOLO_PREDS_DIR = PROJECT_ROOT / "outputs" / "yolo_predictions"

st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🛸",
    layout="wide",
)


@st.cache_resource
def get_classifier(ckpt_path_str: str):
    return load_classifier(ckpt_path_str)


@st.cache_resource
def get_yolo_detector(weights_path_str: str):
    return load_yolo_detector(weights_path_str)


def list_classifier_checkpoints() -> dict[str, Path]:
    ckpts: dict[str, Path] = {}
    best_meta_path = MODELS_DIR / "best_model_meta.json"
    best_arch = None
    if best_meta_path.exists():
        best_arch = json.loads(best_meta_path.read_text(encoding="utf-8")).get("arch")

    if (MODELS_DIR / "best_classifier.pt").exists():
        label = f"Best Model ({best_arch})" if best_arch else "Best Model"
        ckpts[label] = MODELS_DIR / "best_classifier.pt"

    for p in sorted(MODELS_DIR.glob("*_best.pt")):
        if p.name.startswith("yolov8"):
            continue
        arch = p.stem.replace("_best", "")
        ckpts[arch] = p
    return ckpts


def list_sample_images() -> dict[str, Path]:
    samples: dict[str, Path] = {}
    samples_dir = PROJECT_ROOT / "samples"
    cls_test = DATA_DIR / "classification_dataset" / "test"
    for cls in ("bird", "drone"):
        cls_dir = (samples_dir / cls) if (samples_dir / cls).exists() else (cls_test / cls)
        if cls_dir.exists():
            for idx, p in enumerate(sorted(cls_dir.glob("*.jpg"))[:3], start=1):
                samples[f"Classification Test — {cls.capitalize()} #{idx}"] = p

    det_dir = (samples_dir / "detection") if (samples_dir / "detection").exists() else (DATA_DIR / "object_detection_Dataset" / "test" / "images")
    if det_dir.exists():
        for idx, p in enumerate(sorted(det_dir.glob("*.jpg"))[:3], start=1):
            samples[f"Detection Test Scene #{idx}"] = p
    return samples


def main() -> None:
    st.title("Aerial Object Classification & Detection (Bird vs. Drone)")
    st.caption(
        "Deep learning aerial surveillance assistant supporting Custom CNN & Transfer Learning "
        "classification plus YOLOv8 object detection."
    )

    ckpts = list_classifier_checkpoints()
    yolo_path = MODELS_DIR / "yolov8n_best.pt"

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Analysis Mode",
            options=[
                "Combined (Classify + Detect)",
                "Image Classification Only",
                "YOLOv8 Object Detection Only",
            ],
            index=0,
        )

        selected_ckpt_label = None
        if ckpts and mode != "YOLOv8 Object Detection Only":
            selected_ckpt_label = st.selectbox("Classification Model", options=list(ckpts.keys()))

        conf_threshold = 0.25
        if mode != "Image Classification Only":
            conf_threshold = st.slider("YOLOv8 Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)

        st.divider()
        st.markdown("**Available Artifacts**")
        st.write(f"- Classifiers found: `{len(ckpts)}`")
        st.write(f"- YOLOv8 weights: `{'Ready' if yolo_path.exists() else 'Not trained yet'}`")

    tab_predict, tab_compare, tab_eda = st.tabs([
        "Predict & Detect",
        "Model Comparison & Metrics",
        "Dataset EDA",
    ])

    with tab_predict:
        col_src1, col_src2 = st.columns([1.2, 1])
        with col_src1:
            uploaded = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png", "webp"])
        with col_src2:
            samples = list_sample_images()
            sample_choice = st.selectbox(
                "Or pick a sample test image",
                options=["(None)"] + list(samples.keys()),
            )

        image: Image.Image | None = None
        image_name = ""
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            image_name = uploaded.name
        elif sample_choice != "(None)" and sample_choice in samples:
            image = Image.open(samples[sample_choice]).convert("RGB")
            image_name = samples[sample_choice].name

        if image is None:
            st.info("Upload an image or select a sample test image above to run classification and/or object detection.")
        else:
            st.markdown(f"**Input:** `{image_name}` ({image.width}×{image.height}px)")
            col_in, col_out = st.columns(2)
            with col_in:
                st.image(image, caption="Input Image", use_container_width=True)

            if mode in ("Combined (Classify + Detect)", "Image Classification Only"):
                if not ckpts or selected_ckpt_label is None:
                    st.warning("No trained classification model found in `models/`.")
                else:
                    model, meta = get_classifier(str(ckpts[selected_ckpt_label]))
                    cls_res = predict_image(model, meta, image)
                    pred_label = cls_res["predicted_class"].capitalize()
                    conf_pct = cls_res["confidence"] * 100.0

                    st.subheader("Classification Result")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Predicted Category", pred_label)
                    m2.metric("Confidence", f"{conf_pct:.2f}%")
                    m3.metric("Inference Latency", f"{cls_res['latency_ms']:.1f} ms")

                    prob_df = pd.DataFrame({
                        "Class": [k.capitalize() for k in cls_res["probabilities"].keys()],
                        "Probability": list(cls_res["probabilities"].values()),
                    })
                    st.bar_chart(prob_df.set_index("Class"))

            if mode in ("Combined (Classify + Detect)", "YOLOv8 Object Detection Only"):
                if not yolo_path.exists():
                    st.warning("YOLOv8 weights (`models/yolov8n_best.pt`) were not found.")
                else:
                    detector = get_yolo_detector(str(yolo_path))
                    det_res = detect_objects(detector, image, conf=conf_threshold)
                    with col_out:
                        st.image(det_res["annotated_image"], caption="YOLOv8 Object Detection", use_container_width=True)

                    st.subheader("YOLOv8 Detection Summary")
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Birds Detected", det_res["counts"].get("Bird", 0))
                    d2.metric("Drones Detected", det_res["counts"].get("Drone", 0))
                    d3.metric("Detection Latency", f"{det_res['latency_ms']:.1f} ms")

                    if det_res["detections"]:
                        st.dataframe(pd.DataFrame(det_res["detections"]), use_container_width=True)
                    else:
                        st.info("No bounding boxes detected above the selected confidence threshold.")

    with tab_compare:
        comp_json = REPORTS_DIR / "classification_comparison.json"
        if comp_json.exists():
            comp_data = json.loads(comp_json.read_text(encoding="utf-8"))
            st.subheader("Classification Model Benchmark (Held-Out Test Set)")
            table_rows = [
                {
                    "Architecture": r["arch"],
                    "Params": f"{r['total_params']:,}",
                    "Train Time (s)": r["training_time_sec"],
                    "Val Best F1": r["best_val_f1"],
                    "Test Accuracy": r["test_accuracy"],
                    "Test Precision": r["test_precision_macro"],
                    "Test Recall": r["test_recall_macro"],
                    "Test Macro F1": r["test_f1_macro"],
                    "Latency (ms/img)": r["inference_ms_per_image"],
                }
                for r in comp_data
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

            comp_plot = PLOTS_DIR / "model_comparison.png"
            if comp_plot.exists():
                st.image(str(comp_plot), caption="Model Comparison Overview", use_container_width=True)

            st.subheader("Training Curves & Confusion Matrices")
            for r in comp_data:
                arch = r["arch"]
                st.markdown(f"#### `{arch}`")
                c1, c2 = st.columns(2)
                curve_p = PLOTS_DIR / f"{arch}_training_curves.png"
                cm_p = PLOTS_DIR / f"{arch}_confusion_matrix.png"
                if curve_p.exists():
                    c1.image(str(curve_p), caption=f"{arch} Training Curves", use_container_width=True)
                if cm_p.exists():
                    c2.image(str(cm_p), caption=f"{arch} Test Confusion Matrix", use_container_width=True)
        else:
            st.info("Run `python src/evaluate.py` after training to populate model comparison results.")

        yolo_json = REPORTS_DIR / "yolo_metrics.json"
        if yolo_json.exists():
            st.subheader("YOLOv8 Object Detection Metrics")
            ym = json.loads(yolo_json.read_text(encoding="utf-8"))
            st.json(ym)
            sample_preds = sorted(YOLO_PREDS_DIR.glob("*.jpg"))[:4]
            if sample_preds:
                cols = st.columns(len(sample_preds))
                for col, p in zip(cols, sample_preds):
                    col.image(str(p), caption=p.name, use_container_width=True)

    with tab_eda:
        eda_json = REPORTS_DIR / "eda_summary.json"
        if eda_json.exists():
            eda = json.loads(eda_json.read_text(encoding="utf-8"))
            cls_eda = eda["classification_dataset"]
            st.subheader("Classification Dataset Overview")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Images", cls_eda["totals_by_class"]["all"])
            c2.metric("Bird Share", f"{cls_eda['class_balance_pct']['bird']}%")
            c3.metric("Drone Share", f"{cls_eda['class_balance_pct']['drone']}%")

            for plot_name, caption in [
                ("eda_class_distribution.png", "Class Distribution by Split"),
                ("eda_sample_images.png", "Sample Training Images"),
                ("eda_yolo_ground_truth.png", "Sample YOLOv8 Ground-Truth Annotations"),
            ]:
                pp = PLOTS_DIR / plot_name
                if pp.exists():
                    st.image(str(pp), caption=caption, use_container_width=True)
        else:
            st.info("Run `python src/eda.py` to generate exploratory analysis charts.")


if __name__ == "__main__":
    main()
