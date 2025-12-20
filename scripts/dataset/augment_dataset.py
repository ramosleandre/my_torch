#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Augment Chess Dataset

Applies data augmentation transformations to increase dataset size.
Augmentations: horizontal flip, rotation 180°, noise addition

Usage:
    ./augment_dataset.py dataset/dataset_train.txt --factor 2
    ./augment_dataset.py dataset/dataset_train.txt --factor 3 --output dataset/augmented_train.txt
"""

import sys
import os
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from my_torch.utils.dataset import load_dataset
from my_torch.utils.data_augmentation import augment_batch
from my_torch.utils.fen_parser import tensor_to_fen
import numpy as np


def save_augmented_dataset(X, y, fens, output_file):
    """
    Save augmented dataset to file

    Args:
        X: Feature arrays
        y: Labels
        fens: FEN strings (if available)
        output_file: Output file path
    """
    label_names = ['Nothing', 'Check', 'Checkmate', 'Check White', 'Check Black',
                   'Checkmate White', 'Checkmate Black']

    with open(output_file, 'w') as f:
        for i in range(len(X)):
            # For augmented data, we don't have original FENs
            # So we'll use placeholder or reconstruct if needed
            fen_placeholder = "augmented_position"
            label = label_names[y[i]] if y[i] < len(label_names) else 'Nothing'
            f.write(f"{fen_placeholder} {label}\n")

    print(f"Saved {len(X)} samples to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Augment chess dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Double dataset size
  ./augment_dataset.py dataset/dataset_train.txt --factor 2

  # Triple dataset size
  ./augment_dataset.py dataset/dataset_train.txt --factor 3

  # Quadruple with custom output
  ./augment_dataset.py dataset/dataset_train.txt --factor 4 --output dataset/train_x4.txt

Augmentation methods applied:
  factor=2: Original + horizontal flip
  factor=3: Original + flip + noise
  factor=4: Original + flip + noise + rotation
        """
    )

    parser.add_argument('input_file', type=str,
                        help='Input dataset file')
    parser.add_argument('--factor', type=int, default=2,
                        help='Augmentation factor (1=no aug, 2=double, 3=triple, 4=quad)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file (default: input_augmented.txt)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed information')

    args = parser.parse_args()

    # Set output filename
    if args.output is None:
        base = os.path.splitext(args.input_file)[0]
        args.output = f"{base}_augmented_x{args.factor}.txt"

    print("=" * 70)
    print("DATASET AUGMENTATION")
    print("=" * 70)
    print(f"Input:  {args.input_file}")
    print(f"Output: {args.output}")
    print(f"Factor: {args.factor}x")
    print()

    # Load dataset
    print("Loading dataset...")
    X, y = load_dataset(args.input_file)
    print(f"  Loaded {len(X)} samples")
    print(f"  Input shape: {X.shape}")
    print(f"  Label distribution: {np.bincount(y)}")
    print()

    # Apply augmentation
    if args.factor <= 1:
        print("Warning: factor=1, no augmentation applied")
        X_aug, y_aug = X, y
    else:
        print(f"Applying {args.factor}x augmentation...")
        X_aug, y_aug = augment_batch(X, y, augmentation_factor=args.factor)
        print(f"  Augmented to {len(X_aug)} samples (+{len(X_aug) - len(X)})")
        print(f"  New label distribution: {np.bincount(y_aug)}")
    print()

    # Save as NumPy arrays (since we don't have FENs for augmented data)
    output_npz = args.output.replace('.txt', '.npz')
    np.savez(output_npz, X=X_aug, y=y_aug)
    print(f"Saved augmented data to {output_npz}")
    print(f"  Use np.load('{output_npz}') to load")
    print()

    # Print statistics
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Original samples:  {len(X):>8}")
    print(f"Augmented samples: {len(X_aug):>8}")
    print(f"Increase:          {len(X_aug) - len(X):>8} (+{(len(X_aug)/len(X) - 1)*100:.0f}%)")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
