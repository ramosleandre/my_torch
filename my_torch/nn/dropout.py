# -*- coding: utf-8 -*-
"""
Dropout layer
"""

from .module import Module
from ..tensor import Tensor
import numpy as np


class Dropout(Module):
    """
    Dropout: Regularisation technique

    Pendant training: desactive aleatoirement une fraction p des neurones
    Pendant eval: garde tous les neurones actifs

    Evite l'overfitting en forcant le reseau a ne pas trop dependre
    de neurones specifiques.
    """

    def __init__(self, p=0.5):
        """
        Args:
            p: Probabilite de desactiver un neurone (0 a 1)
               p=0.5 signifie 50% des neurones sont desactives
        """
        super().__init__()
        self.p = p
        self._cache = {}

    def forward(self, input: Tensor):
        """
        Forward pass:
        - Training: desactive p% des neurones aleatoirement
        - Eval: garde tout actif

        Args:
            input: Input tensor

        Returns:
            Output avec dropout applique (si training)
        """
        if not self.training:
            # Mode eval: pas de dropout
            return input

        # Mode training: appliquer dropout
        # Generer un masque binaire (0 ou 1)
        mask = np.random.binomial(1, 1 - self.p, size=input.shape)

        # Appliquer le masque et scaler par (1-p) pour garder la meme esperance
        output_data = input.data * mask / (1 - self.p)

        self._cache['mask'] = mask

        return Tensor(output_data, requires_grad=input.requires_grad)

    def backward(self, grad_output: Tensor):
        """
        Backward pass: propage le gradient seulement pour les neurones actifs

        Args:
            grad_output: Gradient de la couche suivante

        Returns:
            Gradient pour la couche precedente
        """
        if not self.training:
            # Mode eval: pas de dropout, gradient passe directement
            return grad_output

        # Mode training: appliquer le meme masque
        mask = self._cache['mask']
        grad_input_data = grad_output.data * mask / (1 - self.p)

        return Tensor(grad_input_data, requires_grad=grad_output.requires_grad)
