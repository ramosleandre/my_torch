"""
LeakyReLU activation function
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class LeakyReLU(Module):
    """
    Applies the Leaky Rectified Linear Unit function element-wise.
    LeakyReLU(x) = max(negative_slope * x, x)
    """

    def __init__(self, negative_slope=0.01):
        """
        Args:
            negative_slope: Controls the angle of the negative slope. Default: 0.01
        """
        super().__init__()
        self.negative_slope = negative_slope
        self._cache = {}

    def forward(self, input: Tensor):
        """
        Forward pass: LeakyReLU(x) = x if x > 0, else negative_slope * x

        Args:
            input: Input tensor

        Returns:
            Output tensor with LeakyReLU applied
        """
        self._cache['input'] = input

        # Apply LeakyReLU: max(negative_slope * x, x)
        output_data = np.where(input.data > 0, input.data, self.negative_slope * input.data)
        return Tensor(output_data, requires_grad=input.requires_grad)

    def backward(self, grad_output: Tensor):
        """
        Backward pass: gradient is 1 where input > 0, else negative_slope

        Args:
            grad_output: Gradient from the next layer

        Returns:
            Gradient with respect to input
        """
        input = self._cache['input']

        # Gradient: 1 if input > 0, else negative_slope
        grad_input_data = grad_output.data * np.where(input.data > 0, 1.0, self.negative_slope)
        return Tensor(grad_input_data, requires_grad=input.requires_grad)
