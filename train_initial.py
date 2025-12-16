#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script to train initial models
"""

import numpy as np
from my_torch.tensor import Tensor
from my_torch.models import ChessNetSimple, ChessNetMedium, ChessNetFull
from my_torch.nn import CrossEntropyLoss
from my_torch.optim import Adam
from my_torch.utils import save_model
from my_torch.utils.dataset import load_dataset


def train_model(model, X, y, epochs=50, lr=0.001):
    """Train a model"""
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss(from_logits=False)

    batch_size = 32

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        # Shuffle data
        indices = np.random.permutation(len(X))
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, len(X), batch_size):
            batch_X = X_shuffled[i:i+batch_size]
            batch_y = y_shuffled[i:i+batch_size]

            x_tensor = Tensor(batch_X)
            y_tensor = Tensor(batch_y.reshape(-1, 1))

            # Forward
            pred = model(x_tensor)
            loss = loss_fn.forward(pred, y_tensor)

            # Backward
            grad = loss_fn.backward()
            model.backward(grad)

            # Update
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.data
            num_batches += 1

        if (epoch + 1) % 5 == 0:
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")


def create_dummy_dataset(num_samples=1000, num_classes=3):
    """Create dummy dataset for initial model"""
    X = np.random.randn(num_samples, 768).astype(np.float32)
    y = np.random.randint(0, num_classes, size=num_samples).astype(np.int32)
    return X, y


def main():
    print("Creating initial models...")

    # Simple model (2 classes)
    print("\n=== Training ChessNetSimple (2 classes) ===")
    X, y = create_dummy_dataset(1000, 2)
    model = ChessNetSimple(768)
    train_model(model, X, y, epochs=20)
    save_model(model, "my_torch_network_simple.nn")
    print("✓ Saved to my_torch_network_simple.nn")

    # Medium model (3 classes)
    print("\n=== Training ChessNetMedium (3 classes) ===")
    X, y = create_dummy_dataset(1000, 3)
    model = ChessNetMedium(768)
    train_model(model, X, y, epochs=20)
    save_model(model, "my_torch_network.nn")
    print("✓ Saved to my_torch_network.nn")

    # Full model (5 classes)
    print("\n=== Training ChessNetFull (5 classes) ===")
    X, y = create_dummy_dataset(1000, 5)
    model = ChessNetFull(768)
    train_model(model, X, y, epochs=20)
    save_model(model, "my_torch_network_full.nn")
    print("✓ Saved to my_torch_network_full.nn")

    print("\n✓ All models created!")


if __name__ == '__main__':
    main()
