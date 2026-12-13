# Deep Learning Practical 6 – Exploring Transformer Architecture

**Attention Mechanisms | DistilBERT | GPT-2 | T5 | NLP | Hugging Face | PyTorch**

## Project Overview

This project explores the fundamentals and practical implementation of Transformer architecture using modern pretrained language models. It covers attention mechanisms, Transformer encoders and decoders, positional encoding, and different NLP applications.

The project includes hands-on implementations of attention mechanisms from scratch, inspection of pretrained models, attention visualization, text generation, translation, summarization, and sentiment analysis.

## Key Concepts & Implementations

- **Self-Attention:** Implemented Scaled Dot-Product Attention and Query, Key, Value operations from scratch.
- **Multi-Head Attention:** Explored multiple attention heads and visualized attention patterns.
- **Positional Encoding:** Implemented sinusoidal positional encoding and studied learned positional embeddings.
- **Layer Normalization:** Implemented LayerNorm and compared it with BatchNorm.
- **Transformer Encoder:** Explored the DistilBERT encoder architecture and its internal parameters.
- **Transformer Decoder:** Studied masked self-attention, causal masking, and cross-attention.
- **Attention Visualization:** Generated attention heatmaps to understand token relationships.
- **Pretrained Models:** Worked with DistilBERT, GPT-2, and T5-small.
- **Text Generation:** Explored greedy decoding, beam search, and KV-cache.
- **NLP Applications:** Implemented sentiment analysis, text summarization, and English-to-French translation.

## Model Comparison

| Model | Architecture | Main Application |
|---|---|---|
| DistilBERT | Encoder-only | Sentiment Analysis |
| GPT-2 | Decoder-only | Text Generation |
| T5-small | Encoder-Decoder | Translation & Summarization |

## Evaluation & Experiments

- Evaluated pretrained DistilBERT on 200 IMDB test reviews.
- Calculated Accuracy, Precision, Recall, and F1-score.
- Generated confusion matrix and performance visualizations.
- Compared performance across different sequence lengths.
- Analyzed attention computation and inference time.
- Examined the impact of KV-cache on text generation speed.

## Technology Stack

- Python
- PyTorch
- TensorFlow / Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Key Learning Outcomes

- Understanding Transformer architecture and attention mechanisms.
- Implementing attention operations using NumPy and PyTorch.
- Understanding encoder-only, decoder-only, and encoder-decoder models.
- Visualizing attention weights and token relationships.
- Working with pretrained Transformer models.
- Understanding autoregressive text generation and decoding strategies.
- Applying Transformers to practical NLP tasks.

## Conclusion

This practical project provides hands-on experience with Transformer architecture and modern NLP models. It connects theoretical concepts with practical implementations using DistilBERT, GPT-2, and T5-small, providing a deeper understanding of attention mechanisms, text generation, and language model applications.

---

**Author:** Parth Solanki  
**Domain:** Deep Learning | Natural Language Processing | Transformers
