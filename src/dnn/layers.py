# =============================================================================
# layers.py
# Dense layer implementation.
# =============================================================================
# Changes from lab version:
#   - Weight initialization changed from *0.01 to He Initialization
#   - Added Adam optimizer for adaptive per-weight learning rates
#     (replaces basic gradient descent)
# =============================================================================

import numpy as np
from dnn.base_layer import Layer


class Dense(Layer):
    """
    Fully connected layer with He Initialization and Adam optimizer.

    Forward : Z = W · X + b
    Backward: computes dW, db via Adam and returns input gradient dX
    """

    def __init__(self, input_size, output_size):
        # --- He Initialization ---
        # Scales weights by sqrt(2/n_in) to prevent vanishing gradients
        # in deep ReLU networks — mandatory for 40+ layer architectures.
        self.weights = np.random.randn(output_size, input_size) * np.sqrt(2 / input_size)
        self.bias    = np.zeros((output_size, 1))

        # --- Adam Optimizer Parameters ---
        self.beta1   = 0.9    # momentum decay
        self.beta2   = 0.999  # velocity decay
        self.epsilon = 1e-8   # prevents division by zero
        self.t       = 0      # timestep counter (for bias correction)

        # moment vectors for weights
        self.mW = np.zeros_like(self.weights)
        self.vW = np.zeros_like(self.weights)

        # moment vectors for bias
        self.mb = np.zeros_like(self.bias)
        self.vb = np.zeros_like(self.bias)

    def forward(self, input):
        self.input = input
        return np.dot(self.weights, self.input) + self.bias

    def backward(self, output_gradient, learning_rate):
        weights_gradient = np.dot(output_gradient, self.input.T)
        input_gradient   = np.dot(self.weights.T, output_gradient)

        # sum bias gradient across batch dimension → shape (n_out, 1)
        bias_gradient = np.sum(output_gradient, axis=1, keepdims=True)

        self.t += 1

        # update first moment (momentum)
        self.mW = self.beta1 * self.mW + (1 - self.beta1) * weights_gradient
        self.mb = self.beta1 * self.mb + (1 - self.beta1) * bias_gradient

        # update second moment (velocity)
        self.vW = self.beta2 * self.vW + (1 - self.beta2) * weights_gradient ** 2
        self.vb = self.beta2 * self.vb + (1 - self.beta2) * bias_gradient ** 2

        # bias correction — compensates for zero initialization at early timesteps
        mW_corrected = self.mW / (1 - self.beta1 ** self.t)
        vW_corrected = self.vW / (1 - self.beta2 ** self.t)
        mb_corrected = self.mb / (1 - self.beta1 ** self.t)
        vb_corrected = self.vb / (1 - self.beta2 ** self.t)

        # Adam weight update: W ← W - α * m̂ / (√v̂ + ε)
        self.weights -= learning_rate * mW_corrected / (np.sqrt(vW_corrected) + self.epsilon)
        self.bias    -= learning_rate * mb_corrected / (np.sqrt(vb_corrected) + self.epsilon)

        return input_gradient