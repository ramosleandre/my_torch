# -*- coding: utf-8 -*-
"""
Gradient Clipping - Evite l'explosion des gradients
"""

import numpy as np


def clip_grad_norm(parameters, max_norm):
    """
    Clip les gradients par leur norme totale

    Si la norme totale des gradients depasse max_norm,
    tous les gradients sont rescales proportionnellement.

    Args:
        parameters: liste de Tensors avec gradients
        max_norm: norme maximale autorisee

    Returns:
        norme totale avant clipping
    """
    total_norm = 0
    for p in parameters:
        if p.grad is not None:
            param_norm = np.linalg.norm(p.grad)
            total_norm += param_norm ** 2
    total_norm = np.sqrt(total_norm)

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            if p.grad is not None:
                p.grad = p.grad * clip_coef

    return total_norm


def clip_grad_value(parameters, clip_value):
    """
    Clip les gradients par valeur

    Chaque valeur de gradient est clippee dans [-clip_value, clip_value]

    Args:
        parameters: liste de Tensors avec gradients
        clip_value: valeur maximale absolue
    """
    for p in parameters:
        if p.grad is not None:
            p.grad = np.clip(p.grad, -clip_value, clip_value)
