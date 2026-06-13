# =============================================================================
# vectorization.py
# Phase 1 — Text Vectorization for Webshell Classification
# =============================================================================
# Converts raw PHP scripts into fixed-size numerical vectors (256-dim)
# using three different techniques: One-Hot, Bag of Words, and TF-IDF.
# =============================================================================

import re
import math
import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
 
VECTOR_SIZE = 256   # fixed input size expected by the DNN
 
# =============================================================================
# SECTION 1 — TOKENIZER
# Splits a raw PHP script string into a list of lowercase tokens.
# =============================================================================
 
def tokenize(script: str) -> list:
    """
    Takes a raw PHP script string and returns a list of tokens.
    Each token is a meaningful unit: keyword, variable, symbol, etc.
 
    """
    script = script.lower()
    tokens = re.findall(r'\$?\w+|[^\w\s]', script)
    return [t for t in tokens if t.strip() != ""]
 
# =============================================================================
# SECTION 2 — VOCABULARY
# Builds a global token dictionary from the training corpus.
# =============================================================================
 
def build_vocabulary(scripts: list) -> dict:
    """
    Loops through all training scripts, tokenizes each one,
    and collects every unique token with its frequency count.
 
    Returns a dict {token: frequency_rank} sorted most → least frequent.
    Must be called on TRAINING DATA ONLY (never on test data).
 
    """
    token_counts = {}
 
    for script in scripts:
        tokens = tokenize(script)
        for token in tokens:
            if token in token_counts:
                token_counts[token] += 1
            else:
                token_counts[token] = 1
 
    # sort by frequency descending (most frequent = index 0)
    sorted_tokens = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
    vocab = {token: idx for idx, (token, count) in enumerate(sorted_tokens)}
 
    print(f"Vocabulary built: {len(vocab)} unique tokens found")
    return vocab
 
 
def get_top_tokens(vocab: dict, vector_size: int = VECTOR_SIZE) -> dict:
    """
    Selects the top `vector_size` most frequent tokens from the vocabulary.
    Re-indexes them from 0 to vector_size-1.
 
    This defines the fixed feature space used by all vectorizers.
    Tokens outside this set are ignored during vectorization.
 
    """
    top_tokens = list(vocab.keys())[:vector_size]
    top_vocab  = {token: idx for idx, token in enumerate(top_tokens)}
 
    print(f"Top vocab: using {len(top_vocab)} tokens out of {len(vocab)} total")
    return top_vocab
 
# =============================================================================
# SECTION 3 — VECTORIZERS
# Three methods to convert a single PHP script into a (VECTOR_SIZE, 1) vector.
# =============================================================================
 
def one_hot(script: str, top_vocab: dict) -> np.ndarray:
    """
    One-Hot Encoding.
    Marks a token's position as 1.0 if it appears in the script, 0.0 otherwise.
    Captures PRESENCE only — does not care about frequency.
 
    Returns:
        np.ndarray of shape (VECTOR_SIZE, 1), values in {0.0, 1.0}
    """
    vector = np.zeros((len(top_vocab), 1), dtype=np.float64)
 
    for token in tokenize(script):
        if token in top_vocab:
            vector[top_vocab[token]][0] = 1.0
 
    return vector
 
 
def bow(script: str, top_vocab: dict) -> np.ndarray:
    """
    Bag of Words (BoW).
    Counts how many times each token appears in the script.
    Captures FREQUENCY — more sensitive than one-hot.
 
    Returns:
        np.ndarray of shape (VECTOR_SIZE, 1), values are raw integer counts
    """
    vector = np.zeros((len(top_vocab), 1), dtype=np.float64)
 
    for token in tokenize(script):
        if token in top_vocab:
            vector[top_vocab[token]][0] += 1.0
 
    return vector
 
 
def compute_idf(scripts: list, top_vocab: dict) -> dict:
    """
    Precomputes the IDF (Inverse Document Frequency) for every token.
    Must be called ONCE on the full training corpus before using tfidf().
 
    IDF(token) = log( N / number_of_scripts_containing_token )
    → Common tokens (appear in all scripts) → IDF ≈ 0  (silenced)
    → Rare tokens (appear in few scripts)   → IDF high (boosted)
 
    Returns:
        dict {token: idf_value}
    """
    N = len(scripts)
    doc_freq = {token: 0 for token in top_vocab}
 
    for script in scripts:
        # use set so each token is counted once per script
        for token in set(tokenize(script)):
            if token in doc_freq:
                doc_freq[token] += 1
 
    idf_scores = {}
    for token in top_vocab:
        df = doc_freq[token]
        idf_scores[token] = math.log(N / df) if df > 0 else 0.0
 
    return idf_scores
 
 
def tfidf(script: str, top_vocab: dict, idf_scores: dict) -> np.ndarray:
    """
    TF-IDF (Term Frequency — Inverse Document Frequency).
    Gives high scores to tokens that are frequent HERE but rare GLOBALLY.
    Best method for detecting suspicious patterns like eval, base64_decode.
 
    TF(token) = count in this script / total tokens in this script
    TF-IDF    = TF × IDF
 
    Requires idf_scores precomputed by compute_idf().
 
    Returns:
        np.ndarray of shape (VECTOR_SIZE, 1), values are float weights
    """
    vector = np.zeros((len(top_vocab), 1), dtype=np.float64)
    tokens = tokenize(script)
    total  = len(tokens) if len(tokens) > 0 else 1
 
    # count raw frequencies in this script
    token_counts = {}
    for token in tokens:
        if token in top_vocab:
            token_counts[token] = token_counts.get(token, 0) + 1
 
    # compute TF × IDF per token
    for token, count in token_counts.items():
        tf  = count / total
        idf = idf_scores.get(token, 0.0)
        vector[top_vocab[token]][0] = tf * idf
 
    return vector
 
# =============================================================================
# SECTION 4 — NORMALIZER
# Scales any vector to [0, 1] range before feeding to the DNN.
# =============================================================================
 
def normalize(vector: np.ndarray) -> np.ndarray:
    """
    Min-Max normalization. Scales all values to [0.0, 1.0].
    Safe against all-zero vectors (returns zeros without crashing).
 
    Required before passing any vector to the DNN — prevents scale mismatch
    between the three vectorization methods.
    """
    min_val = vector.min()
    max_val = vector.max()
 
    if max_val - min_val == 0:
        return vector
 
    return (vector - min_val) / (max_val - min_val)
 
 
# =============================================================================
# SECTION 5 — BATCH VECTORIZER
# Applies a chosen method to an entire list of scripts at once.
# This is what main.py calls.
# =============================================================================
 
def vectorize_all(scripts: list, top_vocab: dict, method: str,
                  idf_scores: dict = None) -> np.ndarray:
    """
    Vectorizes a full list of PHP scripts using the chosen method.
 
    Args:
        scripts    : list of raw PHP strings (X_train or X_test)
        top_vocab  : dict {token: index} from get_top_tokens()
        method     : "one_hot", "bow", or "tfidf"
        idf_scores : required only when method == "tfidf"
 
    Returns:
        np.ndarray of shape (n_samples, VECTOR_SIZE, 1)
    """
    if method == "tfidf" and idf_scores is None:
        raise ValueError("idf_scores is required for tfidf. Call compute_idf() first.")
 
    vectors = []
 
    for script in scripts:
        if method == "one_hot":
            v = one_hot(script, top_vocab)
        elif method == "bow":
            v = bow(script, top_vocab)
        elif method == "tfidf":
            v = tfidf(script, top_vocab, idf_scores)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'one_hot', 'bow', or 'tfidf'.")
 
        vectors.append(normalize(v))
 
    return np.array(vectors)  # shape: (n_samples, VECTOR_SIZE, 1)
 
