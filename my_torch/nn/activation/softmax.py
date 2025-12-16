# -*- coding: utf-8 -*-
"""
Softmax activation function
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class Softmax(Module):
    """
    Applies the Softmax function.
    Softmax(x_i) = exp(x_i) / sum(exp(x_j))

    Converts a vector of values to a probability distribution.
    """

    def __init__(self, axis=-1):
        """
        Args:
            axis: Dimension along which Softmax will be computed. Default: -1
        """
        super().__init__()
        self.axis = axis
        self._cache = {}

    def forward(self, input: Tensor):
        """
        Forward pass: Softmax(x_i) = exp(x_i) / sum(exp(x_j))

        Args:
            input: Input tensor

        Returns:
            Output tensor with Softmax applied (probabilities sum to 1)
        """
        # Subtract max for numerical stability
        input_shifted = input.data - np.max(input.data, axis=self.axis, keepdims=True)

        # Compute exp
        exp_values = np.exp(input_shifted)

        # Normalize to get probabilities
        output_data = exp_values / np.sum(exp_values, axis=self.axis, keepdims=True)

        output = Tensor(output_data, requires_grad=input.requires_grad)
        self._cache['output'] = output

        return output

    def backward(self, grad_output: Tensor):
        """
        Backward pass for Softmax.

        The gradient of Softmax is more complex:
        d(Softmax_i)/d(x_j) = Softmax_i * (delta_ij - Softmax_j)
        where delta_ij is the Kronecker delta

        Args:
            grad_output: Gradient from the next layer

        Returns:
            Gradient with respect to input
        """
        output = self._cache['output']

        # Simplified gradient computation for common case (used with cross-entropy)
        # For batch processing: gradient = output * (grad_output - sum(grad_output * output))
        sum_term = np.sum(grad_output.data * output.data, axis=self.axis, keepdims=True)
        grad_input_data = output.data * (grad_output.data - sum_term)

        return Tensor(grad_input_data, requires_grad=output.requires_grad)
