# -*- coding: utf-8 -*-
"""
DataLoader - Batch iteration with shuffling
"""

import numpy as np


class DataLoader:
    """
    PyTorch-style DataLoader for batch iteration
    
    Usage:
        loader = DataLoader(X, y, batch_size=64, shuffle=True)
        for X_batch, y_batch in loader:
            # training...
    """

    def __init__(self, X, y, batch_size=32, shuffle=True):
        """
        Args:
            X: numpy array of features (N, D)
            y: numpy array of labels (N,)
            batch_size: batch size
            shuffle: shuffle data each epoch
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = len(X)

    def __len__(self):
        """Number of batches"""
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """Iterate over batches"""
        indices = np.arange(self.n_samples)

        if self.shuffle:
            np.random.shuffle(indices)

        for start in range(0, self.n_samples, self.batch_size):
            end = min(start + self.batch_size, self.n_samples)
            batch_idx = indices[start:end]
            yield self.X[batch_idx], self.y[batch_idx]
