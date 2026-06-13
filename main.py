# =============================================================================
# main.py
# Orchestrates the full pipeline: data → vectorization → training → evaluation
# =============================================================================

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import matplotlib.pyplot as plt

from data_loader   import load_data
from vectorization import build_vocabulary, get_top_tokens, compute_idf, vectorize_all
from dnn.model     import Model

# =============================================================================
# CONFIGURATION
# =============================================================================

VECTOR_SIZE       = 256
NUM_LAYERS        = 40
NEURONS_PER_LAYER = 64
LEARNING_RATE     = 0.001   
EPOCHS            = 1000

# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================

print("=" * 50)
print("STEP 1 — Loading data...")
print("=" * 50)
X_train, X_test, y_train, y_test = load_data()

# =============================================================================
# STEP 2 — PREPARE VOCABULARY
# =============================================================================

print("\n" + "=" * 50)
print("STEP 2 — Preparing vocabulary...")
print("=" * 50)
vocab      = build_vocabulary(X_train)
top_vocab  = get_top_tokens(vocab, vector_size=VECTOR_SIZE)
idf_scores = compute_idf(X_train, top_vocab)

# =============================================================================
# STEP 3 — TRAIN AND EVALUATE (one per vectorization method)
# =============================================================================

methods = ["one_hot", "bow", "tfidf"]
results = {}

for method in methods:
    print("\n" + "=" * 50)
    print(f"STEP 3 — Training with: {method.upper()}")
    print("=" * 50)

    # vectorize
    print("Vectorizing training data...")
    X_tr = vectorize_all(X_train, top_vocab, method=method, idf_scores=idf_scores)
    X_te = vectorize_all(X_test,  top_vocab, method=method, idf_scores=idf_scores)

    print(f"Train shape: {X_tr.shape}")   # (1322, 256, 1)
    print(f"Test  shape: {X_te.shape}")   # (330,  256, 1)

    # build model
    print(f"Building {NUM_LAYERS}-layer DNN...")
    model = Model.build(
        input_size=VECTOR_SIZE,
        num_layers=NUM_LAYERS,
        neurons_per_layer=NEURONS_PER_LAYER
    )

    # train
    print(f"Training for {EPOCHS} epochs...")
    errors = model.fit(
        X_tr, y_train,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        batch_size=32,
        verbose=False   # set True to print loss every epoch
    )

    # evaluate
    acc = model.accuracy(X_te, y_test)
    print(f"Final accuracy [{method}]: {acc * 100:.2f}%")

    results[method] = {"errors": errors, "accuracy": acc}

# =============================================================================
# STEP 4 — PLOT LOSS CURVES
# =============================================================================

print("\n" + "=" * 50)
print("STEP 4 — Saving loss curves...")
print("=" * 50)

plt.figure(figsize=(10, 6))
for method, data in results.items():
    plt.plot(data["errors"], label=f"{method} (acc={data['accuracy']*100:.1f}%)")

plt.title("Loss Convergence — One-Hot vs BoW vs TF-IDF (40-layer DNN)")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/plots/convergence.png")
plt.show()
print("Plot saved to results/plots/convergence.png")

# =============================================================================
# STEP 5 — FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 50)
print("FINAL RESULTS SUMMARY")
print("=" * 50)
for method, data in results.items():
    print(f"{method:10} → accuracy: {data['accuracy']*100:.2f}%")