"""Streamlit web application for Fashion-MNIST garment recognition."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import CLASS_NAMES, DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH
from src.predict import (
    InvalidImageError,
    ModelNotFoundError,
    load_trained_model,
    predict_garment,
)

st.set_page_config(
    page_title="Garment Recognition (Fashion-MNIST)",
    page_icon="👕",
    layout="centered",
)


@st.cache_resource
def get_model(model_path: str):
    """Load and cache the trained Keras CNN model."""
    return load_trained_model(model_path)


def load_training_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict | None:
    """Load saved training and evaluation metrics if available."""
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_sidebar(metrics: dict | None) -> bool:
    """Render sidebar information, model metrics, and preprocessing options."""
    with st.sidebar:
        st.header("Preprocessing Options")
        invert_colors = st.checkbox(
            "Invert image colors",
            value=False,
            help=(
                "Fashion-MNIST garments appear bright on a dark background. "
                "Enable this if your photo has a dark garment on a bright white background."
            ),
        )

        st.divider()
        st.header("Model Performance")
        if metrics:
            col1, col2 = st.columns(2)
            col1.metric("Train Acc", f"{metrics['train_accuracy']:.2%}")
            col2.metric("Val Acc", f"{metrics['val_accuracy']:.2%}")
            st.metric("Test Acc", f"{metrics['test_accuracy']:.2%}")
            st.caption(
                f"Best epoch: {metrics.get('best_epoch', '-')}"
                f" / {metrics.get('epochs_completed', '-')}"
            )
            if metrics.get("per_class_metrics"):
                with st.expander("Per-category test scores"):
                    scores = pd.DataFrame(metrics["per_class_metrics"]).T
                    st.dataframe(scores, use_container_width=True)
            if metrics.get("confusion_matrix"):
                with st.expander("Test confusion matrix"):
                    matrix = pd.DataFrame(
                        metrics["confusion_matrix"],
                        index=CLASS_NAMES,
                        columns=CLASS_NAMES,
                    )
                    st.caption("Rows are the true categories; columns are model predictions.")
                    st.dataframe(matrix, use_container_width=True)
        else:
            st.info(
                "Training metrics not found yet. Run `python train.py` to train "
                "the model and record accuracy metrics."
            )

        st.divider()
        st.header("Supported Categories")
        st.markdown("\n".join(f"- {name}" for name in CLASS_NAMES))

    return invert_colors


def main() -> None:
    """Render the Streamlit garment recognition interface."""
    st.title("Garment Recognition App")
    st.write(
        "Upload a garment image to classify it into one of the 10 Fashion-MNIST "
        "categories using a TensorFlow/Keras Convolutional Neural Network (CNN)."
    )

    st.info(
        "**Model Scope & Limitations:** The CNN is trained on **Fashion-MNIST**, "
        "which contains small **28 × 28 grayscale** images of centered clothing "
        "items on plain dark backgrounds. Predictions may be less reliable for "
        "real-world photos with cluttered backgrounds, varied colors, lighting "
        "differences, or unusual camera viewpoints."
    )

    metrics = load_training_metrics()
    invert_colors = render_sidebar(metrics)

    uploaded_file = st.file_uploader(
        "Upload a garment image (PNG, JPG, JPEG, BMP, WEBP, TIFF)",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tiff", "tif"],
        help="Images are converted to grayscale, resized to 28×28 pixels, and normalized.",
    )

    if uploaded_file is None:
        st.caption("Select an image file above to run garment classification.")
        return

    try:
        model = get_model(str(DEFAULT_MODEL_PATH))
        result = predict_garment(
            uploaded_file,
            model=model,
            invert=invert_colors,
        )
    except InvalidImageError as exc:
        st.error(f"Invalid or unsupported upload: {exc}")
        return
    except ModelNotFoundError as exc:
        st.error(
            f"{exc}\n\nRun `python train.py` in the project directory, then refresh this page."
        )
        return
    except Exception as exc:  # pragma: no cover - defensive UI fallback
        st.error(f"Unexpected error while processing the upload: {exc}")
        return

    st.subheader("Prediction Results")
    img_col, pred_col = st.columns([1, 1], gap="medium")

    with img_col:
        st.image(
            result.original_image,
            caption=f"Uploaded Image ({uploaded_file.name})",
            use_container_width=True,
        )
        st.image(
            result.preprocessed_preview,
            caption="Model Input (28 × 28 Grayscale)",
            width=140,
        )

    with pred_col:
        st.metric("Predicted Garment Category", result.predicted_class)
        st.metric("Confidence Score", f"{result.confidence:.2%}")
        st.caption(
            "Confidence is the model’s score for its top category, not a guarantee. "
            "It may be overconfident, especially on ordinary photos outside the training data."
        )
        st.progress(min(max(result.confidence, 0.0), 1.0))

        st.markdown("**Top 3 Matches**")
        for label, score in result.top_predictions[:3]:
            st.write(f"- **{label}**: {score:.2%}")

    st.subheader("Class Confidence Distribution")
    probs_df = pd.DataFrame(
        {
            "Category": [name for name, _ in result.top_predictions],
            "Confidence": [score for _, score in result.top_predictions],
        }
    )
    st.bar_chart(probs_df.set_index("Category"))


if __name__ == "__main__":
    main()
