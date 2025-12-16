# -*- coding: utf-8 -*-
"""
Sequential container
"""

from .module import Module


class Sequential(Module):
    """
    Sequential container - empile les couches dans l'ordre
    """

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)
        for i, layer in enumerate(self.layers):
            self._modules[f'layer_{i}'] = layer

    def forward(self, x):
        """Forward pass through all layers"""
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, grad_output):
        """Backward pass through all layers in reverse"""
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def add(self, layer):
        """Add a layer to the sequential"""
        self.layers.append(layer)
        self._modules[f'layer_{len(self.layers)-1}'] = layer
