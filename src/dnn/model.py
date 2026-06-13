# =============================================================================
# model.py
# Model class — forward pass, backpropagation, training loop, and evaluation.
# =============================================================================
# Changes from lab version:
#   - Replaced sample-by-sample training with mini-batch gradient descent
#     (processes 32 samples at once — ~30x faster in pure NumPy)
# =============================================================================

import random
import numpy as np
from dnn.layers      import Dense
from dnn.activations import Relu, Sigmoid
from dnn.losses      import binary_cross_entropy, binary_cross_entropy_prime


class Model:

    def __init__(self, network: list):
        """
        Args:
            network: ordered list of Layer objects (Dense, Relu, Sigmoid, ...)
                     defining the full architecture from input to output.
        """
        self.network = network

    # =========================================================================
    # MODEL FACTORY
    # =========================================================================

    @staticmethod
    def build(input_size: int, num_layers: int, neurons_per_layer: int):
        """
        Automatically constructs a deep network using a loop.
        Avoids manual layer stacking which is error-prone at 40+ layers.

        Architecture:
            [Dense(n_in → neurons) → ReLU] × num_layers
            → Dense(neurons → 1) → Sigmoid

        Args:
            input_size        : size of the input vector (256 for this project)
            num_layers        : number of hidden layers (40 for this project)
            neurons_per_layer : width of each hidden layer (64 for this project)

        Returns:
            Model instance ready for training.

        Example:
            model = Model.build(input_size=256, num_layers=40, neurons_per_layer=64)
        """
        network = []

        for i in range(num_layers):
            n_in  = input_size if i == 0 else neurons_per_layer
            n_out = neurons_per_layer
            network.append(Dense(n_in, n_out))  # He Init handled inside Dense
            network.append(Relu())

        # output layer: single neuron + sigmoid → P(webshell) ∈ (0, 1)
        network.append(Dense(neurons_per_layer, 1))
        network.append(Sigmoid())

        return Model(network)

    # =========================================================================
    # FORWARD PASS
    # =========================================================================

    def predict(self, input_data):
        """
        Runs a full forward pass through all layers sequentially.
        Accepts a single sample (256, 1) or a full batch (256, batch_size).
        Returns raw probability output — not a class label.
        """
        output = input_data
        for layer in self.network:
            output = layer.forward(output)
        return output

    def predict_class(self, input_data):
        """
        Returns binary class prediction: 1 (webshell) or 0 (benign).
        Applies a 0.5 decision threshold on the sigmoid output.
        """
        return (self.predict(input_data) >= 0.5).astype(int)

    # =========================================================================
    # TRAINING LOOP — Mini-Batch Gradient Descent + Adam
    # =========================================================================

    def fit(self, x_train, y_train, epochs=1000, learning_rate=0.001,
            batch_size=32, verbose=True):
        """
        Trains the model using mini-batch gradient descent.
        Processes `batch_size` samples simultaneously as matrix operations,
        which is ~30x faster than sample-by-sample training in pure NumPy.

        Adam weight updates are handled inside Dense.backward().

        Args:
            x_train       : list of input vectors, each shape (input_size, 1)
            y_train       : list of integer labels (0 or 1)
            epochs        : number of full passes over the training data
            learning_rate : step size passed to Adam optimizer
            batch_size    : number of samples per mini-batch (default 32)
            verbose       : if True, prints loss after every epoch

        Returns:
            errors : list of average BCE loss values per epoch
                     (used to generate convergence plots)
        """
        errors = []
        n      = len(x_train)

        # pre-stack full dataset into matrices — avoids per-sample reshaping
        X = np.hstack([x.reshape(-1, 1) for x in x_train])  # shape (256, n)
        Y = np.array(y_train).reshape(1, -1)                  # shape (1,   n)

        for e in range(epochs):

            # shuffle sample order every epoch to prevent order bias
            idx = list(range(n))
            random.shuffle(idx)

            epoch_error = 0
            num_batches = 0

            for start in range(0, n, batch_size):
                end       = min(start + batch_size, n)
                batch_idx = idx[start:end]

                X_batch = X[:, batch_idx]   # (256, batch_size)
                Y_batch = Y[:, batch_idx]   # (1,   batch_size)

                # forward pass
                output = self.predict(X_batch)

                # accumulate batch loss
                epoch_error += binary_cross_entropy(Y_batch, output)
                num_batches += 1

                # backward pass — gradients flow through reversed layer list
                grad = binary_cross_entropy_prime(Y_batch, output)
                for layer in reversed(self.network):
                    grad = layer.backward(grad, learning_rate)

            # average loss across all batches this epoch
            epoch_error /= num_batches
            errors.append(epoch_error)

            if verbose:
                print(f"Epoch {e+1}/{epochs} — loss: {epoch_error:.6f}")

        return errors

    # =========================================================================
    # EVALUATION
    # =========================================================================

    def accuracy(self, X_test, y_test):
        """
        Computes classification accuracy on a labeled test set.

        Args:
            X_test : list of input vectors, each shape (256, 1)
            y_test : list of true integer labels (0 or 1)

        Returns:
            accuracy : float between 0.0 and 1.0
        """
        correct = 0

        for x, y in zip(X_test, y_test):
            x    = np.array(x).reshape(-1, 1)
            pred = self.predict_class(x)
            if pred == y:
                correct += 1

        return correct / len(X_test)