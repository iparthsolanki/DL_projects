# Deep Learning – Comprehensive Practical Implementation

<p align="center">
  **ANN | CNN | RNN | GRU | OpenCV | Transformers | NLP | Computer Vision**
</p>

<p align="center">
  A comprehensive Deep Learning project covering neural networks, image processing, handwritten digit recognition, time-series forecasting, and Transformer-based NLP applications.
</p>

---

## Project Overview

This project demonstrates the practical implementation of fundamental and advanced Deep Learning concepts through five different tasks.

It covers Artificial Neural Networks (ANN) for wine classification, OpenCV-based image processing and face detection, Convolutional Neural Networks (CNN) for handwritten digit recognition, GRU-based temperature forecasting, and pretrained Transformer models for NLP applications.

The project focuses on understanding model architectures, data preprocessing, training strategies, performance evaluation, and practical applications of Deep Learning.

## Project Modules

| Step | Project | Technologies |
|---|---|---|
| 1 | Wine Classification using ANN | TensorFlow, Keras, Scikit-learn |
| 2 | Image Processing & Face Detection | OpenCV, NumPy |
| 3 | Handwritten Digit Recognition | CNN, ANN, TensorFlow |
| 4 | Temperature Forecasting | RNN, GRU, Pandas |
| 5 | Transformer-based NLP Applications | Hugging Face, DistilBERT, GPT-2 |

## 1. Wine Classification using Artificial Neural Network

Developed an ANN model to classify wine samples into three different cultivars using the Wine Recognition dataset.

**Implementation:**
- Dataset exploration and statistical analysis.
- Missing-value inspection.
- Train-test splitting.
- Feature scaling using StandardScaler.
- One-hot encoding of target labels.
- ANN architecture using Keras Sequential API.
- Model training and validation.
- Classification report and confusion matrix.
- Model saving in H5 format.

**Model Architecture:**
- Input Layer: 13 features.
- Hidden Layer 1: 16 neurons, ReLU.
- Hidden Layer 2: 8 neurons, ReLU.
- Output Layer: 3 neurons, Softmax.

<badge color="success">Test Accuracy: 97.22%</badge>

## 2. OpenCV – Image Processing & Face Detection

Explored classical Computer Vision techniques using five sample images from Scikit-image.

**Implementation:**
- Image loading and visualization.
- Image resizing to 256 × 256.
- BGR to HSV colour-space conversion.
- Blue colour detection using colour masking.
- Bitwise image operations.
- Morphological operations: Erosion and Dilation.
- Sobel X and Sobel Y edge detection.
- Face detection using Haar Cascade.
- Comparison of different `minNeighbors` values.
- Saving processed images and visualizations.

**Experiment:** Compared face detection with `minNeighbors=2` and `minNeighbors=8` to understand the effect of detector sensitivity.

## 3. Handwritten Digit Recognition using CNN

Built and compared CNN and ANN architectures using the MNIST Handwritten Digits dataset.

**Dataset:**
- Training samples: 20,000.
- Testing samples: 4,000.
- Image dimensions: 28 × 28 pixels.
- Classes: Digits 0–9.
- Pixel normalization: 0–1.

**CNN Architecture:**
- Conv2D (16 filters)
- MaxPooling2D
- Conv2D (32 filters)
- MaxPooling2D
- Flatten
- Dense (64 neurons)
- Output Dense (10 neurons, Softmax)

**ANN Baseline:**
- Flatten
- Dense (128 neurons)
- Dense (64 neurons)
- Output Dense (10 neurons, Softmax)

### Model Comparison

| Model | Parameters | Test Accuracy |
|---|---:|---:|
| CNN | 56,714 | 97.72% |
| ANN | 109,386 | 95.50% |

The CNN achieved better test accuracy with fewer trainable parameters than the ANN baseline.

Additional experiments include feature-map visualization, confusion matrix, classification report, and incorrect prediction analysis.

<badge color="success">CNN Test Accuracy: 97.72%</badge>

## 4. GRU-Based Temperature Forecasting

Developed a Recurrent Neural Network using GRU to predict the next day's minimum temperature based on the previous 30 days of temperature observations.

**Dataset:** Daily Minimum Temperatures in Melbourne (1981–1990).

**Implementation:**
- Time-series data loading and exploration.
- Date parsing and missing-value inspection.
- Temperature trend visualization.
- Chronological 80:20 train-test split.
- MinMaxScaler for feature scaling.
- Sequence generation using a 30-day lookback window.
- GRU model development.
- Training and validation loss visualization.
- Actual vs predicted temperature comparison.
- Naive baseline comparison.

**GRU Architecture:**
- GRU layer: 32 units.
- Activation: Tanh.
- Output: Dense(1).
- Optimizer: Adam.
- Loss: Mean Squared Error.

### Forecasting Performance

| Model | RMSE | MAE |
|---|---:|---:|
| GRU | 2.241°C | 1.754°C |
| Naive Baseline | 2.481°C | 1.953°C |

The GRU model achieved lower forecasting errors than the naive baseline on the test dataset.

## 5. Transformers – NLP Applications

Explored pretrained Transformer models using Hugging Face pipelines without additional model training or fine-tuning.

**A. Fill-Mask Prediction**
- Model: DistilBERT (`distilbert-base-uncased`).
- Predicts masked words based on surrounding context.
- Generates top three candidate predictions with scores.

**B. Extractive Question Answering**
- Model: DistilBERT (`distilbert-base-cased-distilled-squad`).
- Extracts answers from provided paragraphs.
- Tests questions across ISRO, Taj Mahal, Indian Railways, UPI, and Mumbai.
- Evaluates predictions using expected answers and confidence scores.
- Demonstrates limitations with unanswerable questions.

**Result:** 8 out of 10 questions matched the expected answers under the notebook's manual checking logic.

**C. Text Generation**
- Model: DistilGPT-2 (`distilgpt2`).
- Generates text continuations from user prompts.
- Compares multiple generated outputs.
- Experiments with temperature values of 0.5 and 1.5.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow & Keras | Neural network development |
| OpenCV | Image processing and face detection |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Preprocessing and evaluation |
| Hugging Face Transformers | Pretrained NLP models |
| PyTorch | Transformer ecosystem support |
| Google Colab | Development environment |

## Key Learning Outcomes

- ANN architecture and multiclass classification.
- Feature scaling and one-hot encoding.
- Image processing and colour-space conversion.
- Morphological operations and edge detection.
- Haar Cascade face detection.
- CNN architecture and feature-map visualization.
- Model comparison and parameter analysis.
- RNN and GRU-based time-series forecasting.
- Sequence generation and chronological data splitting.
- Forecasting evaluation using RMSE and MAE.
- Transformer-based fill-mask prediction.
- Extractive question answering.
- Autoregressive text generation and temperature control.

## Conclusion

This project provides hands-on experience across multiple areas of Deep Learning, including structured-data classification, Computer Vision, image recognition, time-series forecasting, and Natural Language Processing.

By implementing ANN, CNN, GRU, OpenCV techniques, and pretrained Transformer models, the project builds a practical understanding of different neural network architectures and their real-world applications.

---

## Author

**Parth Solanki**

BCA (Hons) Student | AI/ML | Deep Learning | Computer Vision | NLP | Generative AI

## License

This project is intended for educational, academic, and portfolio purposes.
