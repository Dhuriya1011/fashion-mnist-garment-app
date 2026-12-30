"""Create a labeled preview grid of Fashion-MNIST training images."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf

from src.config import CLASS_NAMES


def main() -> None:
    (images, labels), _ = tf.keras.datasets.fashion_mnist.load_data()
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    cell_width, image_size, label_height = 210, 168, 36
    columns = 5
    rows = 2
    canvas = Image.new(
        "RGB",
        (columns * cell_width, rows * (image_size + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for class_index, class_name in enumerate(CLASS_NAMES):
        sample_index = int(np.flatnonzero(labels == class_index)[0])
        row, column = divmod(class_index, columns)
        x = column * cell_width
        y = row * (image_size + label_height)
        sample = Image.fromarray(images[sample_index], mode="L").resize(
            (image_size, image_size), Image.Resampling.NEAREST
        )
        canvas.paste(sample.convert("RGB"), (x + (cell_width - image_size) // 2, y))
        bounds = draw.textbbox((0, 0), class_name, font=font)
        text_width = bounds[2] - bounds[0]
        draw.text(
            (x + (cell_width - text_width) // 2, y + image_size + 8),
            class_name,
            fill="black",
            font=font,
        )

    output_path = output_dir / "fashion_mnist_samples.png"
    canvas.save(output_path)
    print(f"Saved dataset preview to: {output_path}")


if __name__ == "__main__":
    main()
