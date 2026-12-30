"""Train the real-photo model using the small 10-class clothing dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from train_products import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LABELS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    build_model,
)

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "clothing-dataset-small"
BATCH_SIZE = 32
HEAD_EPOCHS = 12
FINE_TUNE_EPOCHS = 15


def image_dataset(data_root: Path, split: str, class_names=None, shuffle: bool = False):
    folder = data_root / split
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Missing {folder}. Extract the small dataset so train/, validation/, and test/ "
            "are directly inside data/clothing-dataset-small/."
        )
    return tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=42,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_ROOT,
        help="Dataset folder containing train/, validation/, and test/.",
    )
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    train_ds = image_dataset(args.data_dir, "train", shuffle=True)
    class_names = train_ds.class_names
    # Rescale pixels to [0, 1] and align labels across all three official splits.
    train_ds = train_ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = image_dataset(args.data_dir, "validation", class_names=class_names).map(
        lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE
    )
    test_ds = image_dataset(args.data_dir, "test", class_names=class_names).map(
        lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    train_labels = np.concatenate([y.numpy() for _, y in train_ds])
    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(class_names)), y=train_labels
    )
    class_weights = {i: float(weight) for i, weight in enumerate(weights)}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True
        ),
    ]
    print("Training the classification head on pretrained MobileNetV2 features...")
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Fine-tune only the top part of the pretrained image backbone at a low rate.
    backbone = next(
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2_")
    )
    backbone.trainable = True
    for layer in backbone.layers[:-25]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Fine-tuning the final MobileNetV2 layers...")
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    all_val_accuracy = head_history.history["val_accuracy"] + fine_history.history["val_accuracy"]
    all_train_accuracy = head_history.history["accuracy"] + fine_history.history["accuracy"]
    best_epoch = int(np.argmax(all_val_accuracy))
    # Reload the best checkpoint across both training stages.
    model = tf.keras.models.load_model(MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    predictions = probabilities.argmax(axis=1)
    true_labels = np.concatenate([y.numpy() for _, y in test_ds])
    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "class_names": class_names,
        "train_accuracy": float(all_train_accuracy[best_epoch]),
        "val_accuracy": float(all_val_accuracy[best_epoch]),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "best_epoch": best_epoch + 1,
        "per_class_metrics": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1_score": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": confusion_matrix(
            true_labels, predictions, labels=list(range(len(class_names)))
        ).tolist(),
    }
    LABELS_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Categories: {', '.join(class_names)}")
    print(f"Best validation accuracy: {metrics['val_accuracy']:.2%}")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
