# -*- coding: utf-8 -*-
"""
Base Optimizer class
"""


class Optimizer:
    """
    Base class for all optimizers.

    Un optimizer met a jour les poids du reseau en fonction des gradients.
    """

    def __init__(self, parameters, lr=0.01):
        """
        Args:
            parameters: Iterator de Tensors a optimiser (poids du reseau)
            lr: Learning rate (taux d'apprentissage)
        """
        self.parameters = list(parameters)
        self.lr = lr

    def step(self):
        """
        Effectue une etape d'optimisation (met a jour les poids).
        Doit etre implemente par les sous-classes.
        """
        raise NotImplementedError

    def zero_grad(self):
        """
        Remet tous les gradients a zero.
        A appeler avant chaque backward pass.
        """
        for param in self.parameters:
            param.zero_grad()
