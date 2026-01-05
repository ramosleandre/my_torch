# -*- coding: utf-8 -*-
"""
Data Augmentation utilities (generic)
"""

import numpy as np


def add_noise(tensor, noise_level=0.01):
    """Add random noise to tensor for regularization"""
    noise = np.random.randn(*tensor.shape) * noise_level
    return tensor + noise


def shuffle_data(X, y):
    """Shuffle X and y arrays together"""
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]
