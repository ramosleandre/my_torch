# -*- coding: utf-8 -*-
"""
Cross Entropy Loss
"""

from ..module import Module
from ...tensor import Tensor
import numpy as np


class CrossEntropyLoss(Module):
    """
    Cross Entropy Loss: L = -sum(y_true * log(y_pred))

    Mesure la difference entre deux distributions de probabilite.
    Utilise pour la classification multi-classe.

    IMPORTANT: Si predictions ne sont pas des probas (pas de softmax),
    utiliser from_logits=True pour appliquer softmax automatiquement.
    """

    def __init__(self, from_logits=False):
        """
        Args:
            from_logits: Si True, applique softmax sur les predictions
        """
        super().__init__()
        self.from_logits = from_logits
        self._cache = {}

    def forward(self, prediction: Tensor, target: Tensor):
        """
        Forward: L = -mean(sum(target * log(prediction)))

        Args:
            prediction: Predictions du modele (logits ou probas)
            target: Labels (one-hot encoded ou indices de classe)

        Returns:
            Loss (scalaire)
        """
        pred_data = prediction.data

        # Si from_logits=True, appliquer softmax
        if self.from_logits:
            # Softmax: exp(x) / sum(exp(x))
            pred_shifted = pred_data - np.max(pred_data, axis=-1, keepdims=True)
            exp_pred = np.exp(pred_shifted)
            pred_data = exp_pred / np.sum(exp_pred, axis=-1, keepdims=True)

        # Clip pour eviter log(0)
        pred_data = np.clip(pred_data, 1e-15, 1 - 1e-15)

        # Si target est indices (pas one-hot), convertir
        if len(target.data.shape) == 1 or target.data.shape[-1] == 1:
            # Target = indices de classe
            batch_size = pred_data.shape[0]
            target_indices = target.data.astype(int).flatten()

            # Cross entropy pour indices
            loss_data = -np.mean(np.log(pred_data[np.arange(batch_size), target_indices]))
        else:
            # Target = one-hot encoded
            loss_data = -np.mean(np.sum(target.data * np.log(pred_data), axis=-1))

        self._cache['prediction'] = prediction
        self._cache['target'] = target
        self._cache['pred_proba'] = pred_data

        return Tensor(loss_data, requires_grad=prediction.requires_grad)

    def backward(self):
        """
        Backward: d(CE)/d(pred) = pred - target (si softmax + CE combines)
                  ou -target / pred (si juste CE)

        Returns:
            Gradient par rapport aux predictions
        """
        target = self._cache['target']
        pred_proba = self._cache['pred_proba']

        # Si target est indices, convertir en one-hot
        if len(target.data.shape) == 1 or target.data.shape[-1] == 1:
            batch_size = pred_proba.shape[0]
            num_classes = pred_proba.shape[-1]
            target_indices = target.data.astype(int).flatten()

            target_onehot = np.zeros((batch_size, num_classes))
            target_onehot[np.arange(batch_size), target_indices] = 1
        else:
            target_onehot = target.data

        # Gradient simplifie si from_logits (softmax + CE)
        if self.from_logits:
            # Gradient: (pred_proba - target) / batch_size
            batch_size = pred_proba.shape[0]
            grad_data = (pred_proba - target_onehot) / batch_size
        else:
            # Gradient: -target / pred_proba
            batch_size = pred_proba.shape[0]
            grad_data = -(target_onehot / pred_proba) / batch_size

        return Tensor(grad_data, requires_grad=self._cache['prediction'].requires_grad)
