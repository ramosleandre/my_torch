# -*- coding: utf-8 -*-
"""
Adam optimizer
"""

from .optimizer import Optimizer
import numpy as np


class Adam(Optimizer):
    """
    Adam (Adaptive Moment Estimation)

    Combine momentum + adapte le learning rate pour chaque parametre.
    Generalement le meilleur choix par defaut.

    Formule:
        m = beta1*m + (1-beta1)*grad           # 1er moment (momentum)
        v = beta2*v + (1-beta2)*grad^2         # 2eme moment (variance)
        m_hat = m / (1 - beta1^t)              # Correction de biais
        v_hat = v / (1 - beta2^t)
        w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
    """

    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        """
        Args:
            parameters: Poids du reseau a optimiser
            lr: Learning rate (0.001 est un bon defaut pour Adam)
            betas: (beta1, beta2) coefficients pour moments
            eps: Petit nombre pour stabilite numerique
            weight_decay: Regularisation L2
        """
        super().__init__(parameters, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        # Moments pour chaque parametre
        self.m = [np.zeros_like(p.data) for p in self.parameters]  # 1er moment
        self.v = [np.zeros_like(p.data) for p in self.parameters]  # 2eme moment
        self.t = 0  # Compteur d'iterations

    def step(self):
        """
        Met a jour les poids avec Adam.
        """
        self.t += 1

        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            grad = param.grad

            # Weight decay (L2 regularization)
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data

            # Update 1er moment (momentum)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad

            # Update 2eme moment (variance)
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)

            # Correction de biais
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update poids
            param.data = param.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
