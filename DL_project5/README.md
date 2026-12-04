# Movie Review Sentiment Analysis using Deep Learning

<p align="center">
  **Deep Learning | NLP | ANN | SimpleRNN | LSTM | GRU | TensorFlow | Keras**
</p>

<p align="center">
  An end-to-end Natural Language Processing project that uses deep learning and recurrent neural networks to classify IMDB movie reviews as Positive or Negative.
</p>

---

## Project Overview

This project focuses on building and comparing different deep learning architectures for **Movie Review Sentiment Analysis** using the IMDB Movie Reviews dataset.

The objective is to develop models that understand textual information and predict whether a movie review expresses positive or negative sentiment.

The project follows a complete NLP workflow, including dataset exploration, duplicate removal, text cleaning, tokenization, vocabulary creation, sequence padding, and preprocessing.

Multiple neural network architectures are implemented and compared, including a baseline ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU. The project also explores manual RNN and LSTM implementations using NumPy to understand their internal working mechanisms.

Special attention is given to Recurrent Neural Network concepts such as Backpropagation Through Time (BPTT), vanishing and exploding gradients, gradient clipping, gradient flow, and long-term dependency learning.

## Dataset Information

The project uses the IMDB Movie Reviews dataset.

| Property | Description |
|---|---|
| Total Dataset Records | 50,000 |
| Input Feature | Movie Review |
| Target Variable | Sentiment |
| Positive Reviews | 25,000 |
| Negative Reviews | 25,000 |
| Classification Type | Binary Classification |

## Key Features

- **Data Exploration:** Analyze dataset structure, sentiment distribution, missing values, and duplicate records.
- **Text Preprocessing:** Clean reviews and prepare text for deep learning models.
- **Tokenization:** Convert words into numerical sequences using a Keras Tokenizer.
- **Sequence Padding:** Apply pre-padding and truncation to maintain consistent input lengths.
- **ANN Baseline:** Build a baseline neural network for sentiment classification.
- **Manual RNN Implementation:** Understand RNN forward propagation using NumPy and verify results with Keras.
- **SimpleRNN:** Implement and evaluate a basic recurrent neural network.
- **LSTM:** Explore gated memory mechanisms for learning long-term dependencies.
- **GRU:** Implement a gated recurrent architecture and compare it with LSTM.
- **Gradient Analysis:** Study vanishing gradients, exploding gradients, and gradient clipping.
- **Model Comparison:** Compare ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU.
- **Sentiment Prediction:** Implement a custom `predict_sentiment()` function for new movie reviews.

## Technical Workflow

1. Dataset loading and inspection.
2. Duplicate removal and text cleaning.
3. Review length analysis.
4. Tokenization and vocabulary creation.
5. Sequence padding and train-test splitting.
6. ANN baseline model development.
7. SimpleRNN implementation and training.
8. BPTT and gradient-flow analysis.
9. LSTM and GRU implementation.
10. Model evaluation and comparison.
11. Sequence-length robustness testing.
12. Error analysis and custom sentiment prediction.

## Model Evaluation

Models are evaluated using multiple classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curves
- Training and Validation Loss
- Training Time and Parameter Count

Additional experiments compare gradient flow, hidden-unit sensitivity, and model performance across short, medium, and long reviews.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow & Keras | Deep Learning |
| NumPy | Numerical operations and manual implementations |
| Pandas | Data manipulation |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data splitting and model evaluation |
| Google Colab | Notebook execution |

## Key Learning Outcomes

- Understanding NLP preprocessing and text representation.
- Building ANN and recurrent neural network architectures.
- Understanding SimpleRNN, LSTM, and GRU.
- Implementing manual recurrent operations using NumPy.
- Understanding Backpropagation Through Time.
- Analyzing vanishing and exploding gradient problems.
- Comparing recurrent architectures using evaluation metrics.
- Performing error analysis and sequence-length robustness testing.

## Conclusion

This project demonstrates the practical implementation of deep learning techniques for text-based sentiment classification. By comparing ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU architectures, it provides an understanding of how recurrent networks process sequential data and learn contextual relationships in movie reviews.

The experiments also highlight the importance of gradient optimization, model complexity, sequence length, and evaluation metrics when selecting an appropriate architecture for NLP classification tasks.
