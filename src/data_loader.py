# =============================================================================
# data_loader.py
# Loads, balances, and splits the PHP dataset for training.
# =============================================================================

import os
import random

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_PATH = os.path.join("data", "BlackWihephp")

# =============================================================================
# SECTION 1 — FILE LOADER
# Reads every .php file and labels it based on filename prefix
# black_xxxx.php → label 1 (webshell)
# white_xxxx.php → label 0 (benign)
# =============================================================================

def load_raw_files(data_path=DATA_PATH):
    data = []

    for filename in os.listdir(data_path):
        if not filename.endswith(".php"):
            continue

        if filename.startswith("black_"):
            label = 1
        elif filename.startswith("white_"):
            label = 0
        else:
            continue

        file_path = os.path.join(data_path, filename)
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            data.append((content, label))
        except Exception as e:
            print(f"Could not read {filename}: {e}")
            continue

    print(f"Total files loaded: {len(data)}")
    return data

# =============================================================================
# SECTION 2 — BALANCER
# Undersamples majority class to get exact 50/50 distribution
# =============================================================================

def balance_dataset(data, seed=42):
    random.seed(seed)

    webshells = [(c, l) for c, l in data if l == 1]
    benign    = [(c, l) for c, l in data if l == 0]

    min_size = min(len(webshells), len(benign))

    balanced = random.sample(webshells, min_size) + random.sample(benign, min_size)
    random.shuffle(balanced)

    print(f"After balancing: {min_size} webshells, {min_size} benign")
    return balanced

# =============================================================================
# SECTION 3 — TRAIN/TEST SPLIT
# 80% train, 20% test — stratified (50/50 balance preserved in both sets)
# =============================================================================

def train_test_split(data, test_ratio=0.2, seed=42):
    random.seed(seed)

    webshells = [(c, l) for c, l in data if l == 1]
    benign    = [(c, l) for c, l in data if l == 0]

    random.shuffle(webshells)
    random.shuffle(benign)

    n_test = int(len(webshells) * test_ratio)

    test_data  = webshells[:n_test]  + benign[:n_test]
    train_data = webshells[n_test:]  + benign[n_test:]

    random.shuffle(test_data)
    random.shuffle(train_data)

    X_train = [c for c, l in train_data]
    y_train = [l for c, l in train_data]
    X_test  = [c for c, l in test_data]
    y_test  = [l for c, l in test_data]

    print(f"Train: {len(X_train)} samples")
    print(f"Test:  {len(X_test)} samples")
    print(f"Train — webshells: {sum(y_train)} | benign: {len(y_train)-sum(y_train)}")
    print(f"Test  — webshells: {sum(y_test)}  | benign: {len(y_test)-sum(y_test)}")

    return X_train, X_test, y_train, y_test

# =============================================================================
# MASTER FUNCTION — call this from main.py
# vocabulary is built separately in vectorization.py
# =============================================================================

def load_data():
    raw                              = load_raw_files()
    balanced                         = balance_dataset(raw)
    X_train, X_test, y_train, y_test = train_test_split(balanced)
    return X_train, X_test, y_train, y_test


# =============================================================================
# =============================================================================

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    print(f"\nReady to train!")
    print(f"X_train: {len(X_train)} scripts")
    print(f"X_test:  {len(X_test)} scripts")