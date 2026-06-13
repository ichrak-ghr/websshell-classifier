# =============================================================================
# base_layer.py
# Abstract base class for all layers in the network.
# =============================================================================
# Every layer (Dense, Activation) inherits from this class.
# Subclasses must implement forward() and backward().
# =============================================================================

class Layer:
    def __init__(self):
        self.input  = None
        self.output = None

    def forward(self, input):
        """
        Computes the output of the layer given an input.
        Must be implemented by every subclass.
        """
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        """
        Computes the input gradient and updates parameters.
        Must be implemented by every subclass.
        """
        raise NotImplementedError