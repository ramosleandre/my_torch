from .module import Module
from ..tensor import Tensor, randn, zeros
import numpy as np


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, init='xavier'):
        """
        Linear layer with proper weight initialization

        Args:
            in_features: Number of input features
            out_features: Number of output features
            bias: Whether to use bias
            init: Weight initialization method ('xavier', 'he', 'normal')
                - 'xavier': Xavier/Glorot initialization (good for sigmoid/tanh)
                - 'he': He initialization (good for ReLU)
                - 'normal': Simple normal distribution (0.01 std)
        """
        super().__init__()

        # Initialize weights based on method
        weight_data = np.random.randn(out_features, in_features).astype(np.float32)

        if init == 'xavier':
            # Xavier/Glorot initialization
            std = np.sqrt(2.0 / (in_features + out_features))
            weight_data *= std
        elif init == 'he':
            # He initialization (better for ReLU)
            std = np.sqrt(2.0 / in_features)
            weight_data *= std
        elif init == 'normal':
            # Simple normal initialization
            weight_data *= 0.01
        else:
            raise ValueError(f"Unknown initialization method: {init}")

        self._parameters['weight'] = Tensor(weight_data, requires_grad=True)

        if bias:
            self._parameters['bias'] = zeros(out_features, requires_grad=True)
        else:
            self._parameters['bias'] = None

        self._cache = {}

    def forward(self, input : Tensor):
        self._cache['input'] = input

        # y = x @ W.T + b
        output = input @ self._parameters['weight'].T
        if self._parameters['bias'] is not None:
            output = output + self._parameters['bias']
        return output
    
    def backward(self, grad_output : Tensor):
        input = self._cache['input']
        weight = self._parameters['weight']

        # weight gradient
        grad_weight = grad_output.T @ input
        self._parameters['weight'].grad = grad_weight.data

        # bias gradient
        if self._parameters['bias'] is not None:
            grad_bias = grad_output.sum(axis=0)
            self._parameters['bias'].grad = grad_bias.data
    
        # input gradient
        grad_input = grad_output @ weight
        return grad_input