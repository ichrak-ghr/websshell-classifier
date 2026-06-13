# Webshell Classifier — Deep Learning vs Classical ML

> AI Algorithms Project | National Higher School of Mathematics | 2025/2026

## Overview

This project demonstrates the power of **End-to-End Deep Learning** by classifying PHP webshells without any manual feature engineering. Instead of handcrafting features (e.g. counting `eval()` calls), we feed raw vectorized PHP scripts directly into a custom Dense Neural Network (DNN) built entirely from scratch — no PyTorch, no TensorFlow.

---

## Project Structure

```
webshell-classifier/
│
├── data/
│   └── BlackWihephp/
│
├── src/
│   ├── data_loader.py
│   ├── vectorization.py
│   └── dnn/
│       ├── base_layer.py
│       ├── layers.py
│       ├── activations.py
│       ├── losses.py
│       └── model.py
│
├── results/
│   └── plots/
│       └── convergence.png
│
├── report/
│   └── report.pdf             
│
├── main.py
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Data Preparation (`data_loader.py`)
- Loads all PHP files from `data/BlackWihephp/`
- Labels files based on filename prefix: `black_` → 1 (webshell), `white_` → 0 (benign)
- Balances the dataset to a 50/50 class distribution (826 each)
- Splits into 80% train / 20% test (stratified)

### 2. Vectorization (`vectorization.py`)
Raw PHP scripts are converted into fixed-size **256-dimensional numerical vectors** using three methods:

| Method | Description |
|---|---|
| **One-Hot** | Binary presence of each token (0 or 1) |
| **Bag of Words** | Raw frequency count of each token |
| **TF-IDF** | Statistically weighted score — boosts rare suspicious tokens, suppresses common syntax |

### 3. Deep Neural Network (`src/dnn/`)
A custom DNN built from scratch:
- **40 hidden layers** constructed automatically via `Model.build()`
- **He Initialization** — prevents vanishing gradients in deep ReLU networks
- **Adam Optimizer** — adaptive learning rate for faster, more stable convergence
- **Mini-batch training** — batch size 32 for computational efficiency
- **ReLU** activation in all hidden layers
- **Sigmoid** activation in the output layer (binary classification)
- **Binary Cross Entropy** loss

### 4. Training & Evaluation (`main.py`)
- Trains one model per vectorization method (3 total)
- 1000 epochs, learning rate = 0.001
- Evaluates final accuracy on the balanced test set
- Generates convergence plot comparing all 3 methods

---

## Results

| Vectorization | Test Accuracy |
|---|---|
| One-Hot       | 97.88%        |
| Bag of Words  | 96.36%        |
| TF-IDF        | 97.27%        |

---
## Hyperparameter Sensitivity

| Parameter | Optimal | Sensitive? |
|---|---|---|
| Vocabulary size N | 256 (One-Hot/BoW), 1024 (TF-IDF) | Low for One-Hot/BoW, high for TF-IDF |
| Network depth L | 40 | Low (~2% range) |
| Learning rate α | 0.001 | High — diverges at α ≥ 0.1 |
| Batch size | 32 | Low (<1.5% range) |

---
## Hyperparameters

| Parameter | Value |
|---|---|
| Input vector size N | 256 |
| Hidden layers L | 40 |
| Neurons per layer | 64 |
| Activation (hidden) | ReLU |
| Activation (output) | Sigmoid |
| Loss function | Binary Cross Entropy |
| Optimizer | Adam (β1=0.9, β2=0.999) |
| Learning rate | 0.001 |
| Batch size | 32 |
| Epochs | 1000 |
| Train/Test split | 80% / 20% |
| Dataset balance | 50% webshell / 50% benign |
| Random seed | 42 |

---

## Installation

```bash
# clone the repo
git clone https://github.com/ichrak-ghr/webshell-classifier.git
cd webshell-classifier

# create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux/Mac

# install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

This will:
1. Load and balance the PHP dataset
2. Build vocabulary and vectorize all scripts
3. Train a 40-layer DNN with each vectorization method
4. Print final accuracy for each method
5. Save the convergence plot to `results/plots/convergence.png`

---

## Requirements

```
numpy
matplotlib
```

---

## Key Design Decisions

**Why no PyTorch/TensorFlow?**
Building the DNN from scratch forces a deep understanding of forward passes, backpropagation, and gradient flow — the core of the course objectives.

**Why He Initialization?**
With 40 layers and ReLU activations, standard random initialization causes vanishing gradients. He Init scales weights by `sqrt(2/n_in)` to keep signal variance stable across all layers.

**Why Adam over SGD?**
Adam adapts the learning rate per weight using momentum and velocity estimates, making it significantly faster and more stable than basic gradient descent for deep architectures.

**Why TF-IDF over One-Hot/BoW?**
TF-IDF suppresses common PHP syntax and boosts rare suspicious tokens like `eval`, `base64_decode`, `system` — making it theoretically the most informative representation for webshell detection. Its practical advantage is partially limited by vocabulary truncation to 256 features; a larger vector size would reveal its full advantage.

---

## Authors

- **GHRIB Ichrak Esabah** — 3rd year CCS student
- **ZERRARGA Yousra** — 3rd year CCS student