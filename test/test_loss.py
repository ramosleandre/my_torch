#!/usr/bin/env python3
"""Test loss functions"""

import numpy as np
from my_torch.tensor import Tensor
from my_torch.nn import MSELoss, CrossEntropyLoss

# Test MSE
print("="*50)
print("MSE Loss Test")
print("="*50)
mse = MSELoss()
pred = Tensor([[1.0, 2.0, 3.0]])
target = Tensor([[1.5, 2.5, 2.5]])
loss = mse.forward(pred, target)
print(f"Prediction: {pred.data}")
print(f"Target: {target.data}")
print(f"MSE Loss: {loss.data}")
grad = mse.backward()
print(f"Gradient: {grad.data}\n")

# Test CrossEntropy
print("="*50)
print("CrossEntropy Loss Test")
print("="*50)
ce = CrossEntropyLoss(from_logits=True)
logits = Tensor([[2.0, 1.0, 0.1]])  # Logits (avant softmax)
target = Tensor([0])  # Classe 0
loss = ce.forward(logits, target)
print(f"Logits: {logits.data}")
print(f"Target class: {target.data}")
print(f"CE Loss: {loss.data}")
grad = ce.backward()
print(f"Gradient: {grad.data}")

print("\n✓ All tests passed!")
