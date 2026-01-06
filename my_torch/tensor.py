# -*- coding: utf-8 -*-
"""
Tensor class - Wrapper around numpy arrays with gradient support
"""

import numpy as np


class Tensor:
    """
    Wrapper around numpy array that also stores gradient.
    """

    def __init__(self, data, requires_grad=False):
        """
        Args:
            data: data (numpy array or list)
            requires_grad: if True, will compute gradient for this tensor
        """
        if isinstance(data, Tensor):
            self.data = data.data
        if not isinstance(data, np.ndarray):
            data = np.array(data)
        self.data = np.astype(data, np.float32)
        self.grad = None
        self.requires_grad = requires_grad

    @property
    def shape(self):
        """Returns the shape of the tensor"""
        return self.data.shape
    
    @property
    def T(self):
        """Returns the transpose of the tensor"""
        return Tensor(self.data.T, requires_grad=self.requires_grad)
    
    def __repr__(self):
        return f"Tensor(data={self.data}, requires_grad={self.requires_grad})"
    
    def __add__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data + other_data, requires_grad=self.requires_grad)
    
    def __mul__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data * other_data, requires_grad=self.requires_grad)
    
    def __matmul__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data @ other_data, requires_grad=self.requires_grad)
    
    def __sub__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data - other_data, requires_grad=self.requires_grad)
    
    def __truediv__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data / other_data, requires_grad=self.requires_grad)
    
    def __neg__(self):
        return Tensor(-self.data, requires_grad=self.requires_grad)
    
    def __radd__(self, other):
        return self.__add__(other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __rsub__(self, other):
        return Tensor(other, requires_grad=self.requires_grad).__sub__(self)

    def mean(self, axis=None):
        """Returns the mean of the tensor along the specified axis"""
        return Tensor(self.data.mean(axis=axis), requires_grad=self.requires_grad)
    
    def sum(self, axis=None):
        """Returns the sum of the tensor along the specified axis"""
        return Tensor(self.data.sum(axis=axis), requires_grad=self.requires_grad)
    
    def max(self, axis=None):
        """Returns the max of the tensor along the specified axis"""
        return Tensor(self.data.max(axis=axis), requires_grad=self.requires_grad)
    
    def argmax(self, axis=None):
        """Returns the indices of the maximum values along an axis"""
        return Tensor(self.data.argmax(axis=axis), requires_grad=self.requires_grad)
    
    def reshape(self, *shape):
        """Returns a tensor with the same data but a new shape"""
        return Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad)
    
    def view(self, *shape):
        """Alias for reshape (PyTorch compatibility)"""
        return self.reshape(*shape)
    
    def transpose(self, *axes):
        """Transpose tensor axes
        
        Args:
            axes: If empty, reverse all axes. If 2 args, swap those axes.
        
        Examples:
            t.transpose()      # Reverse all axes
            t.transpose(0, 2)  # Swap axes 0 and 2
        """
        if len(axes) == 0:
            return Tensor(self.data.T, requires_grad=self.requires_grad)
        elif len(axes) == 2:
            # Swap two axes
            all_axes = list(range(len(self.data.shape)))
            all_axes[axes[0]], all_axes[axes[1]] = all_axes[axes[1]], all_axes[axes[0]]
            return Tensor(np.transpose(self.data, all_axes), requires_grad=self.requires_grad)
        else:
            return Tensor(np.transpose(self.data, axes), requires_grad=self.requires_grad)
    
    def exp(self):
        """Returns the exponential of the tensor elements"""
        return Tensor(np.exp(self.data), requires_grad=self.requires_grad)
    
    def log(self):
        """Returns the natural logarithm of the tensor elements"""
        return Tensor(np.log(self.data), requires_grad=self.requires_grad)
    
    def clip(self, min_val, max_val):
        """Clips the tensor values to be within the specified range"""
        return Tensor(np.clip(self.data, min_val, max_val), requires_grad=self.requires_grad)
    
    def numpy(self):
        """Returns the underlying numpy array"""
        return self.data

    def item(self):
        """Returns the value of a single-element tensor as a standard Python number"""
        return self.data.item()

    def zero_grad(self):
        """Reset gradient to zero"""
        self.grad = None


def zeros(*shape, requires_grad=False):
    return Tensor(np.zeros(shape), requires_grad=requires_grad)

def ones(*shape, requires_grad=False):
    return Tensor(np.ones(shape), requires_grad=requires_grad)

def randn(*shape, requires_grad=False):
    return Tensor(np.random.randn(*shape) * 0.01, requires_grad=requires_grad)

# def tensor(data, requires_grad=False):
#     return Tensor(data, requires_grad=requires_grad)