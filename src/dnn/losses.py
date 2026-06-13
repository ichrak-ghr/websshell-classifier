# =============================================================================
# losses.py
# Loss functions and their derivatives for backpropagation.
# =============================================================================
# This project uses Binary Cross Entropy (BCE) — the standard loss for
# binary classification (webshell vs benign).
#
# MSE is kept for reference but not used in this project.
# =============================================================================

import numpy as np


# =============================================================================
# BINARY CROSS ENTROPY — used for webshell classification
# =============================================================================

def binary_cross_entropy(y_true, y_pred):
    """
    BCE Loss: measures how far predictions are from true binary labels.

    Formula: -mean( y*log(ŷ + ε) + (1-y)*log(1-ŷ + ε) )

    epsilon = 1e-7 prevents log(0) which would cause NaN during training.
    Lower is better — 0.0 means perfect predictions.
    """
    return np.mean(
        -y_true * np.log(y_pred + 1e-7)
        -(1 - y_true) * np.log(1 - y_pred + 1e-7)
    )


def binary_cross_entropy_prime(y_true, y_pred):
    """
    Derivative of BCE with respect to y_pred.
    This gradient starts the backpropagation chain from the output layer.

    epsilon = 1e-7 prevents division by zero.
    """
    return (
        (1 - y_true) / (1 - y_pred + 1e-7)
        - y_true / (y_pred + 1e-7)
    ) / np.size(y_true)


# =============================================================================
# MSE — kept for reference, not used in this project
# =============================================================================

def mse(y_true, y_pred):
    """Mean Squared Error — suitable for regression, not classification."""
    return np.mean(np.power(y_true - y_pred, 2))


def mse_prime(y_true, y_pred):
    """Derivative of MSE."""
    return 2 * (y_pred - y_true) / np.size(y_true)