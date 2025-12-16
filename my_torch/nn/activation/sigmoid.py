"""
Sigmoid activation function
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class Sigmoid(Module):
    """
    Applies the Sigmoid function element-wise.
    Sigmoid(x) = 1 / (1 + exp(-x))
    """

    def __init__(self):
        super().__init__()
        self._cache = {}

    def forward(self, input: Tensor):
        """
        Forward pass: Sigmoid(x) = 1 / (1 + exp(-x))

        Args:
            input: Input tensor

        Returns:
            Output tensor with Sigmoid applied
        """
        # Apply Sigmoid: 1 / (1 + exp(-x))
        # Clip input to prevent overflow in exp
        clipped_input = np.clip(input.data, -500, 500)
        output_data = 1.0 / (1.0 + np.exp(-clipped_input))

        output = Tensor(output_data, requires_grad=input.requires_grad)
        self._cache['output'] = output

        return output

    def backward(self, grad_output: Tensor):
        """
        Backward pass: gradient is sigmoid(x) * (1 - sigmoid(x))

        Args:
            grad_output: Gradient from the next layer

        Returns:
            Gradient with respect to input
        """
        output = self._cache['output']

        # Gradient: sigmoid(x) * (1 - sigmoid(x))
        grad_input_data = grad_output.data * output.data * (1.0 - output.data)
        return Tensor(grad_input_data, requires_grad=output.requires_grad)
