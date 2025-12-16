# -*- coding: utf-8 -*-
"""
Mean Squared Error Loss
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class MSELoss(Module):
    """
    Mean Squared Error Loss: L = (1/N) * sum((y_pred - y_true)^2)

    Mesure l'erreur quadratique moyenne entre prediction et target.
    Utile pour la regression (predire des valeurs continues).
    """

    def __init__(self):
        super().__init__()
        self._cache = {}

    def forward(self, prediction: Tensor, target: Tensor):
        """
        Forward: L = mean((prediction - target)^2)

        Args:
            prediction: Predictions du modele (y_pred)
            target: Valeurs reelles (y_true)

        Returns:
            Loss (scalaire)
        """
        self._cache['prediction'] = prediction
        self._cache['target'] = target

        # MSE = mean((pred - target)^2)
        diff = prediction.data - target.data
        loss_data = np.mean(diff ** 2)

        return Tensor(loss_data, requires_grad=prediction.requires_grad)

    def backward(self):
        """
        Backward: d(MSE)/d(pred) = (2/N) * (prediction - target)

        Returns:
            Gradient par rapport aux predictions
        """
        prediction = self._cache['prediction']
        target = self._cache['target']

        # Gradient: (2/N) * (pred - target)
        N = np.prod(prediction.shape)
        grad_data = (2.0 / N) * (prediction.data - target.data)

        return Tensor(grad_data, requires_grad=prediction.requires_grad)
