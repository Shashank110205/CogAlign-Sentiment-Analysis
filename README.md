# CogAlign-Sentiment-Analysis Text + Cognitive Feature Integration for Sentiment Analysis
Implementation CogAlign model that integrates DistilBERT text embeddings with synthetic cognitive features (like word complexity and sentiment cues) for sentiment analysis on the IMDb dataset. Built in Python using PyTorch and Hugging Face Transformers.

This project implements a **CogAlign**, a model that aligns textual embeddings from BERT with cognitive-inspired auxiliary signals.  
Instead of real EEG or eye-tracking data, this version uses **synthetic cognitive proxies** such as average word length, lexical density, punctuation, and sentiment word presence.

---

## 📌 Overview

The goal of this implementation is to demonstrate how **cognitive features** can be combined with **language model embeddings** to improve sentiment classification.  
The model is trained and evaluated on the **IMDb movie reviews dataset** using the Hugging Face `transformers` library.

---

## 🧩 Architecture

- **Base Model:** DistilBERT (`distilbert-base-uncased`)
- **Cognitive Features:**  
  - Average word length  
  - Lexical density (non-stopword ratio)  
  - Word count (scaled)  
  - Presence of positive/negative sentiment words  
- **Fusion Method:** Concatenation of BERT embedding with scaled cognitive features
- **Classifier:** 2-layer feed-forward neural network with ReLU and dropout
- **Loss Function:** Cross-Entropy
- **Optimizer:** AdamW with linear learning rate scheduler

---

## ⚙️ Training Setup

| Component | Value |
|------------|-------|
| Dataset | IMDb (20000 train, 1000 test) |
| Epochs | 2 |
| Batch Size | 16 |
| Learning Rate | 2e-5 |
| Frameworks | PyTorch, Hugging Face Transformers, NLTK, scikit-learn |

---

## 📈 Results

| Model | Test Accuracy |
|--------|----------------|
| Text Only (DistilBERT) | 0.83 |
| Text + Cognitive Features | **0.84** |

The improvement demonstrates how additional cognitive proxies can enhance text understanding and prediction accuracy.

---

## 📊 Visualization

- **Bar Chart:** Compares accuracies of text-only vs text+cog models  
- **Correlation Heatmap:** Shows relationships between cognitive features and sentiment labels

---

## 💻 How to Run

```bash
# Clone the repository
git clone https://github.com/<your-username>/CogAlign-Sentiment-Analysis.git
cd CogAlign-Sentiment-Analysis

# Run the notebook (in Colab or locally)
