# -*- coding: utf-8 -*-
"""
Stochastic Gradient Descent optimizer
"""

from .optimizer import Optimizer
import numpy as np


class SGD(Optimizer):
    """
    Stochastic Gradient Descent (SGD)

    Formule: w = w - lr * gradient

    Simple et efficace. Peut ajouter du momentum pour accelerer.
    """

    def __init__(self, parameters, lr=0.01, momentum=0.0, weight_decay=0.0):
        """
        Args:
            parameters: Poids du reseau a optimiser
            lr: Learning rate (taux d'apprentissage)
            momentum: Coefficient de momentum (0 = pas de momentum)
            weight_decay: Regularisation L2 (0 = pas de regularisation)
        """
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay

        # Stocker les velocites pour le momentum
        self.velocities = [np.zeros_like(p.data) for p in self.parameters]

    def step(self):
        """
        Met a jour les poids avec SGD (+ momentum optionnel).

        Sans momentum: w = w - lr * grad
        Avec momentum: v = momentum*v + grad
                       w = w - lr * v
        """
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            grad = param.grad

            # Weight decay (L2 regularization)
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data

            # Momentum
            if self.momentum != 0:
                self.velocities[i] = self.momentum * self.velocities[i] + grad
                grad = self.velocities[i]

            # Update: w = w - lr * grad
            param.data = param.data - self.lr * grad
