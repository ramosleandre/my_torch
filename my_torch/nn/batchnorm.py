# -*- coding: utf-8 -*-
"""
Batch Normalization

Normalise les activations pour accelerer l'entrainement.
"""

from .module import Module
from ..tensor import Tensor
import numpy as np


class BatchNorm1d(Module):
    """
    Batch Normalization pour couches fully-connected

    Formule:
        y = gamma * (x - mean) / sqrt(var + eps) + beta

    En training: utilise mean/var du batch
    En eval: utilise running_mean/running_var
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        """
        Args:
            num_features: Nombre de features (neurons)
            eps: Pour stabilite numerique
            momentum: Pour mise a jour des running stats
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Parametres apprenables
        self._parameters['gamma'] = Tensor(np.ones(num_features), requires_grad=True)
        self._parameters['beta'] = Tensor(np.zeros(num_features), requires_grad=True)

        # Stats pour mode eval (non apprenables)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

        self._cache = {}

    def forward(self, input: Tensor):
        if self.training:
            # Mode training: normalise avec stats du batch
            mean = np.mean(input.data, axis=0)
            var = np.var(input.data, axis=0)

            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            # Mode eval: utilise running stats
            mean = self.running_mean
            var = self.running_var

        # Normaliser
        x_norm = (input.data - mean) / np.sqrt(var + self.eps)

        # Scale et shift
        gamma = self._parameters['gamma'].data
        beta = self._parameters['beta'].data
        output = gamma * x_norm + beta

        # Cache pour backward
        self._cache['input'] = input
        self._cache['x_norm'] = x_norm
        self._cache['mean'] = mean
        self._cache['var'] = var

        return Tensor(output, requires_grad=input.requires_grad)

    def backward(self, grad_output: Tensor):
        input = self._cache['input']
        x_norm = self._cache['x_norm']
        mean = self._cache['mean']
        var = self._cache['var']
        gamma = self._parameters['gamma'].data

        N = input.data.shape[0]
        std_inv = 1.0 / np.sqrt(var + self.eps)

        # Gradients des parametres
        self._parameters['gamma'].grad = np.sum(grad_output.data * x_norm, axis=0)
        self._parameters['beta'].grad = np.sum(grad_output.data, axis=0)

        # Gradient de l'input
        dx_norm = grad_output.data * gamma
        dvar = np.sum(dx_norm * (input.data - mean) * -0.5 * (var + self.eps)**(-1.5), axis=0)
        dmean = np.sum(dx_norm * -std_inv, axis=0) + dvar * np.mean(-2 * (input.data - mean), axis=0)

        grad_input = dx_norm * std_inv + dvar * 2 * (input.data - mean) / N + dmean / N

        return Tensor(grad_input, requires_grad=grad_output.requires_grad)
