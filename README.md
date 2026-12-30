# Fashion-MNIST Garment Recognition App

A garment classification application built with **TensorFlow/Keras** (Convolutional Neural Network) and **Streamlit**. The model classifies garment images into the 10 [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist/data) categories:

`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, and `Ankle boot`.

## Project Structure

```text
fashion-mnist-garment-app/
├── app.py                  # Streamlit web UI with st.file_uploader
├── train.py                # Dataset loading, CNN training, evaluation, and saving
├── requirements.txt        # Python dependencies
├── README.md               # Setup, usage, and model limitations
├── models/
│   ├── fashion_mnist_cnn.keras   # Saved trained Keras CNN model
│   └── training_metrics.json     # Recorded train/val/test accuracy metrics
├── src/
│   ├── __init__.py
│   ├── config.py           # Class names, image size, paths, upload constraints
│   ├── data.py             # Fashion-MNIST loader, normalization, and validation split
│   ├── model.py            # TensorFlow/Keras CNN architecture
│   └── predict.py          # Upload validation, 28x28 grayscale preprocessing, inference
└── tests/
    └── test_app.py         # Unit tests for preprocessing, prediction, and error handling
```

## 1. Installation

Create/activate a Python virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
```

The requirements also include `pytest` for running the test suite.

## 2. Train & Evaluate the CNN Model

Run the training script to load Fashion-MNIST, normalize pixel values to `[0, 1]`, reserve 10% of the training set for validation, train the CNN, evaluate on the test set, and save the trained model and `models/training_metrics.json`. The report includes accuracy and loss, per-category precision/recall/F1, and a confusion matrix:

```bash
python train.py
```

Optional flags:

```bash
python train.py --epochs 15 --batch-size 64 --val-split 0.1
```

## 3. Launch the Streamlit App

Start the web application with:

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) and upload a garment image (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, or `.tiff`). The app preserves the image's aspect ratio and centers it on a dark 28 × 28 canvas before prediction. It displays a reminder that confidence is a model score, not a guarantee.

## View Fashion-MNIST Samples

To create a labeled preview image with one sample from each category, run:

```bash
python view_dataset.py
```

The preview is saved as `outputs/fashion_mnist_samples.png`.

Run the unit tests with:

```bash
pytest
```

## Train and Run the Real-Clothing Version

Fashion-MNIST is useful for a learning demo, but its tiny grayscale drawings do not match ordinary clothing photos. The recommended option is the smaller [Clothing Dataset small subset](https://github.com/alexeygrigorev/clothing-dataset-small): 10 categories of real clothing photos with train, validation, and test splits. It is much smaller than the full 44,000-image Kaggle product dataset and is already arranged for training.

1. Open the dataset link, choose **Code → Download ZIP**, and extract the ZIP so the project contains:

   ```text
   data/clothing-dataset-small/train/<category>/<image>.jpg
   data/clothing-dataset-small/validation/<category>/<image>.jpg
   data/clothing-dataset-small/test/<category>/<image>.jpg
   ```

   Keep the existing category folders and split names from the ZIP. Or leave the extracted folder in Downloads and pass its path using `--data-dir` in the training command below.

2. Train using transfer learning with MobileNetV2 pretrained on ImageNet, then fine-tune its top layers for clothing. The first run downloads the pretrained weights. It evaluates the result on the provided test split:

   ```bash
   python train_clothing_small.py --data-dir "data/clothing-dataset-small"
   ```

   The model, category names, and evaluation report are saved in `models/`.

3. Launch the real-clothing app:

   ```bash
   streamlit run app_products.py
   ```

The app predicts among the dataset's 10 categories. This dataset includes real submitted photos, but your own images may still differ in framing, background, and lighting. The larger Kaggle [Fashion Product Images dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) remains supported by `train_products.py` if you decide to use it later.

## Model Limitations & Notes on Real-World Photos

- **Small grayscale input:** Fashion-MNIST images are **28 × 28 pixels in grayscale** with garments centered against a plain dark background.
- **Domain shift on real-world photos:** Because the CNN only sees downscaled 28 × 28 grayscale silhouettes, predictions may be less reliable on real-world photographs that contain cluttered backgrounds, varied colors, shadows, partial crops, or non-frontal viewpoints.
- **Color inversion option:** Fashion-MNIST items are bright on a dark background. If you upload a photo of a dark garment on a bright white background, toggling **"Invert image colors"** in the sidebar may improve results.
