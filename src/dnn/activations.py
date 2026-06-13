# =============================================================================
# activations.py
# Non-linear activation functions for the network.
# =============================================================================
# Each activation wraps a forward function and its derivative (for backprop).
# Usage in this project:
#   - ReLU    → all 40 hidden layers
#   - Sigmoid → output layer only (binary classification)
#   - Tanh    → optional alternative to ReLU in hidden layers
# =============================================================================

import numpy as np
from dnn.base_layer import Layer


class Activation(Layer):
    """
    Base class for all activation functions.
    Takes a forward function and its derivative at construction.
    """
    def __init__(self, activation, activation_prime):
        self.activation       = activation
        self.activation_prime = activation_prime

    def forward(self, input):
        self.input = input
        return self.activation(self.input)

    def backward(self, output_gradient, learning_rate):
        # chain rule: multiply incoming gradient by local derivative
        return np.multiply(output_gradient, self.activation_prime(self.input))


class Relu(Activation):
    """
    Rectified Linear Unit.
    forward : max(0, x)
    backward: 1 if x > 0, else 0

    Used in all hidden layers — compatible with He Initialization.
    Avoids vanishing gradients for positive activations.
    """
    def __init__(self):
        relu       = lambda x: np.where(np.asarray(x) > 0, x, 0)
        relu_prime = lambda x: np.where(np.asarray(x) > 0, 1, 0)
        super().__init__(relu, relu_prime)


class Sigmoid(Activation):
    """
    Sigmoid function.
    forward : 1 / (1 + e^-x)  → outputs in (0, 1)
    backward: σ(x) * (1 - σ(x))

    Used only in the output layer.
    Output is interpreted as P(webshell) — threshold at 0.5.
    """
    def __init__(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        def sigmoid_prime(x):
            s = sigmoid(x)
            return s * (1 - s)

        super().__init__(sigmoid, sigmoid_prime)


class Tanh(Activation):
    """
    Hyperbolic tangent.
    forward : tanh(x)        → outputs in (-1, 1)
    backward: 1 - tanh²(x)

    Optional alternative to ReLU in hidden layers.
    Not used in the main architecture of this project.
    """
    def __init__(self):
        tanh       = lambda x: np.tanh(x)
        tanh_prime = lambda x: 1 - np.tanh(x) ** 2
        super().__init__(tanh, tanh_prime)