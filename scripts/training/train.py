#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Training Script - Train chess neural networks

Usage:
    ./train.py --model little --epochs 50 --batch-size 64
    ./train.py --model medium --data dataset_train.txt --augment 2
    ./train.py --model large --load my_torch_network.nn
    ./train.py --model pro --lr 0.001 --optimizer adam
"""

import sys
import os
import argparse
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.models import ChessNetSimple, ChessNetMedium, ChessNetFull
from my_torch.nn import CrossEntropyLoss
from my_torch.optim import Adam, SGD
from my_torch.utils import save_model, load_model, TrainingLogger
from my_torch.utils.dataset import load_dataset
from my_torch.utils.data_augmentation import augment_batch


# Model architectures (all output 5 classes for consistency)
MODEL_CONFIGS = {
    'little': {
        'class': ChessNetSimple,
        'hidden_sizes': [256, 128],
        'dropout': 0.3,
        'description': 'Small model - Fast training'
    },
    'medium': {
        'class': ChessNetMedium,
        'hidden_sizes': [512, 256, 128],
        'dropout': 0.3,
        'description': 'Medium model - Balanced'
    },
    'large': {
        'class': ChessNetFull,
        'hidden_sizes': [1024, 512, 256],
        'dropout': 0.4,
        'description': 'Large model - High capacity'
    },
    'pro': {
        'class': ChessNetFull,
        'hidden_sizes': [2048, 1024, 512],
        'dropout': 0.5,
        'description': 'Pro model - Maximum capacity'
    }
}


def evaluate(model, X, y, batch_size=100):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0

    for i in range(0, len(X), batch_size):
        batch_X = X[i:i+batch_size]
        batch_y = y[i:i+batch_size]

        x_tensor = Tensor(batch_X)
        pred = model(x_tensor)

        pred_classes = np.argmax(pred.data, axis=1)
        correct += np.sum(pred_classes == batch_y)
        total += len(batch_y)

    model.train()
    return correct / total if total > 0 else 0


def train_model(model, X_train, y_train, X_val, y_val, args, logger):
    """Train model with logging"""

    # Optimizer
    if args.optimizer == 'adam':
        optimizer = Adam(model.parameters(), lr=args.lr)
    elif args.optimizer == 'sgd':
        optimizer = SGD(model.parameters(), lr=args.lr)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Loss
    loss_fn = CrossEntropyLoss(from_logits=False)

    print(f"\nTraining Configuration:")
    print(f"  Model: {args.model}")
    print(f"  Optimizer: {args.optimizer} (lr={args.lr})")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Train samples: {len(X_train)}")
    print(f"  Val samples: {len(X_val)}")
    if args.augment > 1:
        print(f"  Augmentation factor: {args.augment}")
    print()

    best_val_acc = 0

    for epoch in range(args.epochs):
        model.train()

        # Apply data augmentation if requested
        if args.augment > 1:
            X_aug, y_aug = augment_batch(X_train, y_train, args.augment)
        else:
            X_aug, y_aug = X_train, y_train

        # Shuffle
        indices = np.random.permutation(len(X_aug))
        X_shuffled = X_aug[indices]
        y_shuffled = y_aug[indices]

        total_loss = 0
        num_batches = 0

        # Training loop
        for i in range(0, len(X_aug), args.batch_size):
            batch_X = X_shuffled[i:i+args.batch_size]
            batch_y = y_shuffled[i:i+args.batch_size]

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

        # Evaluate
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_acc = evaluate(model, X_train[:5000], y_train[:5000], batch_size=100)
        val_acc = evaluate(model, X_val, y_val, batch_size=100)

        # Log metrics
        logger.log_epoch(
            epoch=epoch+1,
            train_loss=avg_loss,
            train_acc=train_acc,
            val_loss=None,  # Could compute validation loss
            val_acc=val_acc,
            lr=args.lr
        )

        # Print progress
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Loss: {avg_loss:.4f} - "
              f"Train Acc: {train_acc:.4f} - "
              f"Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            # Auto-generate filename with metrics if no custom name
            if args.save_name:
                output_file = args.save_name
            else:
                # Format: ChessNet{Model}_ep{epochs}_loss{loss:.4f}_valacc{val_acc:.4f}.nn
                model_type = args.model.capitalize()
                output_file = f"ChessNet{model_type}_ep{epoch+1}_loss{avg_loss:.4f}_valacc{val_acc:.4f}.nn"

            save_model(model, output_file)
            print(f"  → Best model saved to {output_file}")

    return best_val_acc


def main():
    parser = argparse.ArgumentParser(
        description='Train chess neural network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train small model for 50 epochs
  ./train.py --model little --epochs 50

  # Train medium model with augmentation
  ./train.py --model medium --augment 3 --epochs 100

  # Continue training from existing model
  ./train.py --model large --load my_torch_network.nn --epochs 20

  # Train pro model with custom hyperparameters
  ./train.py --model pro --lr 0.0005 --batch-size 128 --dropout 0.6

Available models:
  little  - Small fast model (256→128)
  medium  - Balanced model (512→256→128)
  large   - Large model (1024→512→256)
  pro     - Professional model (2048→1024→512)
        """
    )

    # Model selection
    parser.add_argument('--model', type=str, required=True,
                        choices=['little', 'medium', 'large', 'pro'],
                        help='Model architecture to use')

    # Data
    parser.add_argument('--data', type=str, default='dataset_train.txt',
                        help='Training dataset file')
    parser.add_argument('--val-data', type=str, default='dataset_test.txt',
                        help='Validation dataset file')
    parser.add_argument('--augment', type=int, default=1,
                        help='Data augmentation factor (1=no augmentation)')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd'],
                        help='Optimizer to use')

    # Model I/O
    parser.add_argument('--load', type=str, default=None,
                        help='Load existing model to continue training')
    parser.add_argument('--output', type=str, default=None,
                        help='Output model file (default: my_torch_network_<model>.nn)')
    parser.add_argument('--save-name', type=str, default=None,
                        help='Custom save name (overrides automatic naming)')

    # Logging
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory to save training logs')
    parser.add_argument('--name', type=str, default=None,
                        help='Custom name for this training run')

    args = parser.parse_args()

    # Set default output filename
    if args.save_name:
        # User provided custom name - use it directly
        args.output = args.save_name
    elif args.output is None:
        # Auto-generate name with metrics (will be updated after training)
        args.output = f"my_torch_network_{args.model}.nn"

    # Set training run name
    if args.name is None:
        args.name = f"{args.model}_{args.optimizer}_lr{args.lr}"

    print("="*70)
    print("MY_TORCH TRAINING")
    print("="*70)
    print(f"Model: {args.model} - {MODEL_CONFIGS[args.model]['description']}")
    print("="*70)

    # Load data
    print(f"\nLoading training data from {args.data}...")
    X_train, y_train = load_dataset(args.data)
    print(f"  Loaded {len(X_train)} training samples")

    print(f"Loading validation data from {args.val_data}...")
    X_val, y_val = load_dataset(args.val_data)
    print(f"  Loaded {len(X_val)} validation samples")

    # Subsample if dataset is too large
    if len(X_train) > 100000:
        print(f"\nDataset is large ({len(X_train)} samples), using subset of 100k")
        indices = np.random.choice(len(X_train), 100000, replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]

    if len(X_val) > 20000:
        print(f"Val dataset is large ({len(X_val)} samples), using subset of 20k")
        indices = np.random.choice(len(X_val), 20000, replace=False)
        X_val = X_val[indices]
        y_val = y_val[indices]

    # Create or load model
    if args.load:
        print(f"\nLoading existing model from {args.load}...")
        # TODO: Implement model loading with architecture detection
        print("  Warning: Model loading not fully implemented yet")
        model = MODEL_CONFIGS[args.model]['class'](768)
    else:
        print(f"\nCreating new {args.model} model...")
        model = MODEL_CONFIGS[args.model]['class'](768)

    model.train()

    # Create logger
    config = {
        'model': args.model,
        'optimizer': args.optimizer,
        'learning_rate': args.lr,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'augmentation_factor': args.augment,
        'train_samples': len(X_train),
        'val_samples': len(X_val)
    }
    logger = TrainingLogger(args.name, log_dir=args.log_dir, config=config)

    # Train
    print(f"\nStarting training...")
    print("="*70)

    best_val_acc = train_model(model, X_train, y_train, X_val, y_val, args, logger)

    # Save final model (already saved as best during training if using auto-naming)
    if args.save_name:
        # Custom name - save final model
        save_model(model, args.save_name)
        print(f"\n✓ Final model saved to {args.save_name}")
    else:
        print(f"\n✓ Best model already saved during training")

    # Save logs
    log_file = logger.save()
    print(f"✓ Training logs saved to {log_file}")

    # Print summary
    logger.print_summary()

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
