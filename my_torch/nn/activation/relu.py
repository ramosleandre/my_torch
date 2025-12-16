"""
ReLU activation function
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class ReLU(Module):
    """
    Applies the Rectified Linear Unit function element-wise.
    ReLU(x) = max(0, x)
    """

    def __init__(self):
        super().__init__()
        self._cache = {}

    def forward(self, input: Tensor):
        """
        Forward pass: ReLU(x) = max(0, x)

        Args:
            input: Input tensor

        Returns:
            Output tensor with ReLU applied
        """
        self._cache['input'] = input

        # Apply ReLU: max(0, x)
        output_data = np.maximum(0, input.data)
        return Tensor(output_data, requires_grad=input.requires_grad)

    def backward(self, grad_output: Tensor):
        """
        Backward pass: gradient is 1 where input > 0, else 0

        Args:
            grad_output: Gradient from the next layer

        Returns:
            Gradient with respect to input
        """
        input = self._cache['input']

        # Gradient: 1 if input > 0, else 0
        grad_input_data = grad_output.data * (input.data > 0)
        return Tensor(grad_input_data, requires_grad=input.requires_grad)
