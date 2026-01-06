# -*- coding: utf-8 -*-
"""
Simple Attention Layer - POC/Bonus

Un mécanisme d'attention simplifié (single-head) pour démontrer
que la lib peut être étendue.

L'attention permet au réseau de "regarder" différentes parties de l'entrée
avec différentes importances.

Formula: Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d)) @ V
"""

import numpy as np
from .module import Module
from .linear import Linear
from ..tensor import Tensor


class SimpleAttention(Module):
    """
    Single-head Self-Attention Layer
    
    Input:  (batch, seq_len, d_model)
    Output: (batch, seq_len, d_model)
    """
    
    def __init__(self, d_model):
        """
        Args:
            d_model: Dimension du modèle (input et output)
        """
        super().__init__()
        self.d_model = d_model
        self.scale = np.sqrt(d_model)
        
        # Projections Q, K, V (Linear layers)
        self.w_q = Linear(d_model, d_model, init='xavier')
        self.w_k = Linear(d_model, d_model, init='xavier')
        self.w_v = Linear(d_model, d_model, init='xavier')
        self.w_o = Linear(d_model, d_model, init='xavier')
        
        # Register modules
        self._modules['w_q'] = self.w_q
        self._modules['w_k'] = self.w_k
        self._modules['w_v'] = self.w_v
        self._modules['w_o'] = self.w_o
        
        # Cache for backward
        self.input = None
        self.Q = None
        self.K = None
        self.V = None
        self.scores = None
        self.attn_weights = None
        self.context = None
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Tensor (batch, seq_len, d_model)
        
        Returns:
            Tensor (batch, seq_len, d_model)
        """
        self.input = x
        batch_size = x.data.shape[0]
        seq_len = x.data.shape[1]
        
        x_flat = Tensor(x.data.reshape(-1, self.d_model))
        
        Q_flat = self.w_q.forward(x_flat)
        K_flat = self.w_k.forward(x_flat)
        V_flat = self.w_v.forward(x_flat)
        
        self.Q = Tensor(Q_flat.data.reshape(batch_size, seq_len, self.d_model))
        self.K = Tensor(K_flat.data.reshape(batch_size, seq_len, self.d_model))
        self.V = Tensor(V_flat.data.reshape(batch_size, seq_len, self.d_model))
        
        K_T = np.transpose(self.K.data, (0, 2, 1))  # (batch, d, seq)
        self.scores = (self.Q.data @ K_T) / self.scale
        
        exp_scores = np.exp(self.scores - np.max(self.scores, axis=-1, keepdims=True))
        self.attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        self.context = self.attn_weights @ self.V.data
        
        context_flat = Tensor(self.context.reshape(-1, self.d_model))
        out_flat = self.w_o.forward(context_flat)
        out = Tensor(out_flat.data.reshape(batch_size, seq_len, self.d_model))
        
        return out
    
    def backward(self, grad_output):
        """
        Backward pass - TODO
        """
        return Tensor(grad_output)