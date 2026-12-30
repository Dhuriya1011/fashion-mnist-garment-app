"""Train a CNN on Kaggle Fashion Product Images (styles.csv + images/)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "fashion-dataset"
MODEL_PATH = PROJECT_ROOT / "models" / "fashion_products_cnn.keras"
LABELS_PATH = PROJECT_ROOT / "models" / "fashion_products_classes.json"
METRICS_PATH = PROJECT_ROOT / "models" / "fashion_products_metrics.json"
IMAGE_HEIGHT, IMAGE_WIDTH = 160, 128


def locate_dataset(data_root: Path) -> tuple[Path, Path]:
    """Find styles.csv and its matching images directory under the given root."""
    csv_candidates = [data_root / "styles.csv", *data_root.glob("**/styles.csv")]
    for csv_path in csv_candidates:
        image_dir = csv_path.parent / "images"
        if csv_path.is_file() and image_dir.is_dir():
            return csv_path, image_dir
    raise FileNotFoundError(
        f"Could not find styles.csv and images/ under {data_root}. "
        "Expected data/fashion-dataset/styles.csv and data/fashion-dataset/images/."
    )


def build_records(data_root: Path, min_images_per_class: int = 100):
    csv_path, image_dir = locate_dataset(data_root)
    frame = pd.read_csv(csv_path, on_bad_lines="skip")
    if "id" not in frame.columns or "articleType" not in frame.columns:
        raise ValueError("styles.csv must contain 'id' and 'articleType' columns.")
    frame = frame.dropna(subset=["id", "articleType"]).copy()
    frame["label"] = frame["articleType"].astype(str).str.strip()
    frame["image_path"] = frame["id"].astype(str).str.replace(r"\.0$", "", regex=True).map(
        lambda image_id: str(image_dir / f"{image_id}.jpg")
    )
    frame = frame[frame["image_path"].map(lambda path: Path(path).is_file())]
    counts = frame["label"].value_counts()
    kept_labels = sorted(counts[counts >= min_images_per_class].index.tolist())
    frame = frame[frame["label"].isin(kept_labels)].reset_index(drop=True)
    if len(kept_labels) < 2 or frame.empty:
        raise ValueError(
            "Not enough usable articleType categories. Check the dataset files and minimum class size."
        )
    labels = {name: index for index, name in enumerate(kept_labels)}
    frame["label_id"] = frame["label"].map(labels)
    return frame, kept_labels


def make_dataset(paths, labels, batch_size: int, training: bool):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, (IMAGE_HEIGHT, IMAGE_WIDTH))
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(min(len(paths), 10000), seed=42)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int) -> tf.keras.Model:
    inputs = layers.Input((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.06),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="image_augmentation",
    )
    x = augmentation(inputs)
    # MobileNetV2 expects RGB values scaled from [0, 255] into [-1, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_scaling")(x)
    backbone = MobileNetV2(
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="fashion_products_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-images-per-class", type=int, default=100)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    frame, class_names = build_records(args.data_dir, args.min_images_per_class)
    train_frame, test_frame = train_test_split(
        frame, test_size=0.15, random_state=42, stratify=frame["label_id"]
    )
    train_frame, val_frame = train_test_split(
        train_frame, test_size=0.12, random_state=42, stratify=train_frame["label_id"]
    )
    train_ds = make_dataset(train_frame.image_path.tolist(), train_frame.label_id.to_numpy(), args.batch_size, True)
    val_ds = make_dataset(val_frame.image_path.tolist(), val_frame.label_id.to_numpy(), args.batch_size, False)
    test_ds = make_dataset(test_frame.image_path.tolist(), test_frame.label_id.to_numpy(), args.batch_size, False)

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=train_frame.label_id.to_numpy(),
    )
    class_weights = {i: float(weight) for i, weight in enumerate(class_weights_array)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    model.save(MODEL_PATH)
    best_epoch = int(np.argmax(history.history["val_accuracy"]))
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    predictions = probabilities.argmax(axis=1)
    true_labels = test_frame.label_id.to_numpy()
    report = classification_report(
        true_labels, predictions, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    metrics = {
        "class_names": class_names,
        "train_accuracy": float(history.history["accuracy"][best_epoch]),
        "val_accuracy": float(history.history["val_accuracy"][best_epoch]),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "best_epoch": best_epoch + 1,
        "per_class_metrics": {
            name: {"precision": float(report[name]["precision"]),
                   "recall": float(report[name]["recall"]),
                   "f1_score": float(report[name]["f1-score"]),
                   "support": int(report[name]["support"])}
            for name in class_names
        },
        "confusion_matrix": confusion_matrix(
            true_labels, predictions, labels=list(range(len(class_names)))
        ).tolist(),
    }
    LABELS_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Images used: {len(frame):,} | Categories: {len(class_names)}")
    print(f"Best validation accuracy: {metrics['val_accuracy']:.2%}")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
