# Smart Recycle Image Classifier

A computer vision project that classifies waste images into **Organic** and **Recyclable** categories using transfer learning with a pretrained **VGG16** model in TensorFlow/Keras.

## Overview

Correctly identifying waste is an important step toward better waste segregation. This project explores an image-classification pipeline that learns visual patterns from waste images and predicts whether an input belongs to the organic or recyclable category.

The model uses **VGG16 pretrained on ImageNet** as the feature extractor, followed by custom fully connected layers for binary classification.

## Problem

Manual waste segregation is time-consuming and error-prone. A computer vision model can assist with automated classification by identifying the category of waste from an image.

## Approach

```text
Input Image
     |
     v
Image Preprocessing
(224 x 224, normalization)
     |
     v
Data Augmentation
(zoom, rotation, flips)
     |
     v
VGG16 - ImageNet Weights
(frozen feature extractor)
     |
     v
Custom Classification Layers
     |
     v
Binary Prediction
     |
     +---- Organic Waste
     |
     +---- Recyclable Waste
```

## Dataset

The training data contains two classes:

| Class | Label | Images |
|---|---:|---:|
| Organic Waste | `O` | 12,565 |
| Recyclable Waste | `R` | 9,999 |
| **Total** | | **22,564** |

The training directory is split into training and validation subsets using an 80/20 split:

- Training: **18,052 images**
- Validation: **4,512 images**
- Input size: **224 × 224 × 3**

## Model

The project uses transfer learning with **VGG16** pretrained on ImageNet.

Key components:

- VGG16 convolutional base with pretrained ImageNet weights
- Frozen pretrained layers for feature extraction
- Flattening and batch normalization
- Fully connected classification layers
- ReLU activations
- Dropout regularization
- Sigmoid output for binary classification
- Adam optimizer
- Binary cross-entropy loss
- AUC used as a training metric

## Data Preprocessing

Images are normalized to the `[0, 1]` range. Training data augmentation includes:

- Zooming
- Rotation
- Horizontal flipping
- Vertical flipping

Validation images are normalized without augmentation.

## Project Structure

```text
Smart-Recycle-Image-Classifier/
├── README.md
└── Smart Recycle Image Classifier/
    ├── README.md
    └── Image_Sort_Classifier/
        ├── Model.ipynb
        ├── Model.py
        ├── h.py
        └── testing.py
```

### Main files

- `Model.ipynb` — model development, dataset exploration, preprocessing, training and experimentation.
- `Model.py` — Python implementation of the model-development pipeline.
- `testing.py` — model loading and image prediction experiments.
- `h.py` — additional model inference/testing experimentation.

## Tech Stack

- **Python**
- **TensorFlow / Keras**
- **VGG16**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **scikit-image**
- **Pillow**
- **tqdm**

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ssrj25/Smart-Recycle-Image-Classifier.git
cd Smart-Recycle-Image-Classifier
```

### 2. Install dependencies

Install the Python packages used by the project:

```bash
pip install tensorflow keras numpy pandas matplotlib scikit-image pillow tqdm
```

### 3. Run the notebook

Open:

```text
Smart Recycle Image Classifier/Image_Sort_Classifier/Model.ipynb
```

Run the notebook cells sequentially to explore the dataset and reproduce the model-development workflow.

## Results

The notebook contains the model training workflow and evaluation experiments. Report final accuracy, AUC, precision, recall and other evaluation metrics here after running the latest reproducible training configuration.

> No performance number is stated here unless it is produced by the current reproducible training run.

## Engineering Notes

This repository focuses on the machine-learning workflow rather than production deployment. The implementation demonstrates:

- Binary image classification
- Transfer learning
- Image preprocessing
- Data augmentation
- Model training and validation
- Model inference

The current repository intentionally preserves the original implementation and experimentation files.

## Future Improvements

- Refactor training and inference into reusable Python modules
- Add a dedicated prediction CLI or web interface
- Add confusion matrix and classification-report evaluation
- Track experiments and model versions
- Add automated tests for preprocessing and inference
- Add deployment using a lightweight inference API

## License

This project is intended for educational and portfolio purposes.
