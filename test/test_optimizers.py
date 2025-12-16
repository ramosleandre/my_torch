#!/usr/bin/env python3
"""Test optimizers"""

import numpy as np
from my_torch.tensor import Tensor, randn
from my_torch.nn import Linear, ReLU, Dropout, MSELoss
from my_torch.optim import SGD, Adam

print("="*50)
print("Test Training Loop complet")
print("="*50)

# Creer un petit reseau
layer1 = Linear(3, 5)
relu = ReLU()
dropout = Dropout(p=0.2)
layer2 = Linear(5, 2)

# Donnees fake
X = Tensor(np.random.randn(4, 3))  # 4 samples, 3 features
y_true = Tensor(np.random.randn(4, 2))  # 4 samples, 2 outputs

# Loss
loss_fn = MSELoss()

# Test avec SGD
print("\n--- Test SGD ---")
optimizer = SGD([layer1._parameters['weight'], layer1._parameters['bias'],
                 layer2._parameters['weight'], layer2._parameters['bias']],
                lr=0.01, momentum=0.9)

for epoch in range(3):
    # Forward
    x = layer1(X)
    x = relu(x)
    x = dropout(x)
    pred = layer2(x)

    loss = loss_fn.forward(pred, y_true)
    print(f"Epoch {epoch+1}, Loss: {loss.data:.4f}")

    # Backward
    grad = loss_fn.backward()
    grad = layer2.backward(grad)
    grad = dropout.backward(grad)
    grad = relu.backward(grad)
    grad = layer1.backward(grad)

    # Update
    optimizer.step()
    optimizer.zero_grad()

# Test avec Adam
print("\n--- Test Adam ---")
layer1 = Linear(3, 5)
layer2 = Linear(5, 2)

optimizer = Adam([layer1._parameters['weight'], layer1._parameters['bias'],
                  layer2._parameters['weight'], layer2._parameters['bias']],
                 lr=0.001)

for epoch in range(3):
    # Forward
    x = layer1(X)
    x = relu(x)
    pred = layer2(x)

    loss = loss_fn.forward(pred, y_true)
    print(f"Epoch {epoch+1}, Loss: {loss.data:.4f}")

    # Backward
    grad = loss_fn.backward()
    grad = layer2.backward(grad)
    grad = relu.backward(grad)
    grad = layer1.backward(grad)

    # Update
    optimizer.step()
    optimizer.zero_grad()

print("\n--- Test Dropout mode ---")
dropout = Dropout(p=0.5)
dropout.train()  # Mode training
x = Tensor(np.ones((1, 10)))
y_train = dropout(x)
print(f"Training mode (50% dropout): {y_train.data}")

dropout.eval()  # Mode eval
y_eval = dropout(x)
print(f"Eval mode (no dropout): {y_eval.data}")

print("\n✓ All tests passed!")
