#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train on real chess dataset
"""

import numpy as np
import sys
from my_torch.tensor import Tensor
from my_torch.models import ChessNetMedium, ChessNetFull
from my_torch.nn import CrossEntropyLoss
from my_torch.optim import Adam
from my_torch.utils import save_model
from my_torch.utils.dataset import load_dataset


def evaluate(model, X_test, y_test, batch_size=100):
    """Evaluate accuracy"""
    model.eval()
    correct = 0
    total = 0

    for i in range(0, len(X_test), batch_size):
        batch_X = X_test[i:i+batch_size]
        batch_y = y_test[i:i+batch_size]

        x_tensor = Tensor(batch_X)
        pred = model(x_tensor)

        pred_classes = np.argmax(pred.data, axis=1)
        correct += np.sum(pred_classes == batch_y)
        total += len(batch_y)

    model.train()
    return correct / total if total > 0 else 0


def main():
    print("Loading dataset...")
    X_train, y_train = load_dataset('dataset_train.txt')
    X_test, y_test = load_dataset('dataset_test.txt')

    print(f"Train: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")

    # Only use first 50k for faster training
    if len(X_train) > 50000:
        indices = np.random.choice(len(X_train), 50000, replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"Using subset: {len(X_train)} samples")

    # Test subset
    if len(X_test) > 10000:
        indices = np.random.choice(len(X_test), 10000, replace=False)
        X_test = X_test[indices]
        y_test = y_test[indices]

    print("\nCreating model...")
    model = ChessNetFull(768)
    model.train()

    optimizer = Adam(model.parameters(), lr=0.001)
    loss_fn = CrossEntropyLoss(from_logits=False)

    epochs = 40
    batch_size = 64

    print(f"\nTraining for {epochs} epochs...")

    for epoch in range(epochs):
        # Shuffle
        indices = np.random.permutation(len(X_train))
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        total_loss = 0
        num_batches = 0

        for i in range(0, len(X_train), batch_size):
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

            if num_batches % 100 == 0:
                print(f"  Batch {num_batches}/{len(X_train)//batch_size}, Loss: {loss.data:.4f}")

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        acc = evaluate(model, X_test, y_test)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Test Accuracy: {acc:.4f}")

    # Save model
    save_model(model, "my_torch_network.nn")
    print("\nModel saved to: my_torch_network.nn")

    # Final evaluation
    acc = evaluate(model, X_test, y_test)
    print(f"Final Test Accuracy: {acc:.4f}")


if __name__ == '__main__':
    main()
