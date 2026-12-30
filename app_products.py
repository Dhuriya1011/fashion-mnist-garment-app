"""Streamlit app for the real-photo Fashion Product Images model."""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

from train_products import IMAGE_HEIGHT, IMAGE_WIDTH

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fashion_products_cnn.keras"
LABELS_PATH = ROOT / "models" / "fashion_products_classes.json"
METRICS_PATH = ROOT / "models" / "fashion_products_metrics.json"

st.set_page_config(page_title="Real Clothing Recognition", page_icon="👚")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError("Train the real-photo model first with: py train_products.py")
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return model, labels


def main():
    st.title("Real Clothing Recognition")
    st.write(
        "Upload a clothing image. This model is trained on real clothing photos "
        "and predicts one of its 10 garment categories."
    )
    st.info(
        "The training set contains contributed clothing photos. Predictions may still be "
        "less reliable for multiple garments, unusual viewpoints, or categories outside its 10 labels."
    )

    st.subheader("Categories this model can recognize")
    st.write(
        "Dress · Hat · Long sleeve · Outwear · Pants · Shirt · Shoes · Shorts · Skirt · T-shirt"
    )

    if METRICS_PATH.is_file():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.caption(f"Held-out test accuracy: {metrics['test_accuracy']:.1%}")

    upload = st.file_uploader("Choose a clothing image", type=["png", "jpg", "jpeg", "webp", "bmp"])
    if upload is None:
        return
    try:
        original = Image.open(upload).convert("RGB")
        model, class_names = load_model()
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not open that image: {exc}")
        return
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    model_image = original.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.LANCZOS)
    batch = np.asarray(model_image, dtype=np.float32)[None, ...] / 255.0
    scores = model.predict(batch, verbose=0)[0]
    order = np.argsort(scores)[::-1][:5]
    col_image, col_prediction = st.columns(2)
    col_image.image(original, caption="Uploaded image", use_container_width=True)
    col_prediction.metric("Predicted article type", class_names[int(order[0])])
    col_prediction.metric("Model score", f"{float(scores[order[0]]):.1%}")
    col_prediction.caption("Scores are model estimates, not guarantees.")
    st.subheader("Other likely categories")
    st.dataframe(
        [{"Category": class_names[int(i)], "Score": f"{float(scores[i]):.1%}"} for i in order],
        hide_index=True,
        use_container_width=True,
    )


main()
