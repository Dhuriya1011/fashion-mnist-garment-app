"""Train and evaluate the Fashion-MNIST CNN garment classifier."""

import argparse
import json
from pathlib import Path

import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.config import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH
from src.data import load_fashion_mnist_data
from src.model import build_cnn_model


def parse_args() -> argparse.Namespace:
    """Parse command-line options for model training."""
    parser = argparse.ArgumentParser(
        description="Train a TensorFlow/Keras CNN on the Fashion-MNIST dataset."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum number of training epochs (default: 15).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size during training (default: 64).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of training data reserved for validation (default: 0.1).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination path for the saved Keras model.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Destination path for saving training and evaluation metrics JSON.",
    )
    return parser.parse_args()


def train_and_evaluate(
    epochs: int = 15,
    batch_size: int = 64,
    val_split: float = 0.1,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Load Fashion-MNIST, train CNN with validation data, evaluate on test set, and save."""
    tf.keras.utils.set_random_seed(42)

    print("Loading and preparing Fashion-MNIST dataset...")
    dataset = load_fashion_mnist_data(val_split=val_split, random_state=42)
    print(
        f"Dataset shapes -> train: {dataset.x_train.shape}, "
        f"val: {dataset.x_val.shape}, test: {dataset.x_test.shape}"
    )
    print(f"Class names ({len(dataset.class_names)}): {', '.join(dataset.class_names)}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_cnn_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("\nTraining CNN model...")
    history = model.fit(
        dataset.x_train,
        dataset.y_train,
        validation_data=(dataset.x_val, dataset.y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    best_epoch_idx = max(
        range(len(history.history["val_accuracy"])),
        key=lambda i: history.history["val_accuracy"][i],
    )
    train_acc = float(history.history["accuracy"][best_epoch_idx])
    val_acc = float(history.history["val_accuracy"][best_epoch_idx])
    train_loss = float(history.history["loss"][best_epoch_idx])
    val_loss = float(history.history["val_loss"][best_epoch_idx])

    print("\nEvaluating final model on the test set...")
    test_loss, test_acc = model.evaluate(dataset.x_test, dataset.y_test, verbose=0)
    test_probabilities = model.predict(dataset.x_test, batch_size=batch_size, verbose=0)
    test_predictions = test_probabilities.argmax(axis=1)
    per_class_report = classification_report(
        dataset.y_test,
        test_predictions,
        labels=list(range(len(dataset.class_names))),
        target_names=list(dataset.class_names),
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(
        dataset.y_test, test_predictions, labels=list(range(len(dataset.class_names)))
    )

    # Ensure the final best-weight model is saved at model_path.
    model.save(model_path)

    metrics = {
        "epochs_completed": len(history.history["accuracy"]),
        "best_epoch": best_epoch_idx + 1,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "per_class_metrics": {
            name: {
                "precision": float(per_class_report[name]["precision"]),
                "recall": float(per_class_report[name]["recall"]),
                "f1_score": float(per_class_report[name]["f1-score"]),
                "support": int(per_class_report[name]["support"]),
            }
            for name in dataset.class_names
        },
        "confusion_matrix": confusion.tolist(),
        "class_names": list(dataset.class_names),
        "history": {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n--- Training & Evaluation Summary ---")
    print(f"Best Epoch:          {metrics['best_epoch']} / {metrics['epochs_completed']}")
    print(f"Training Accuracy:   {train_acc:.4%}")
    print(f"Validation Accuracy: {val_acc:.4%}")
    print(f"Test Accuracy:       {float(test_acc):.4%}")
    print(f"Test Loss:           {float(test_loss):.4f}")
    print(f"Saved model to:      {model_path}")
    print(f"Saved metrics to:    {metrics_path}")
    return metrics


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
    )
