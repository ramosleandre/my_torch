#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate Model on Test Set

Comprehensive evaluation with metrics and confusion matrix.

Usage:
    ./evaluate.py my_torch_network.nn dataset/dataset_test.txt
    ./evaluate.py models_weights/ChessNetFull.nn dataset/dataset_test.txt --verbose
    ./evaluate.py my_torch_network.nn dataset/dataset_test.txt --confusion-matrix
"""

import sys
import os
import argparse
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from my_torch.tensor import Tensor
from my_torch.models import ChessNetSimple, ChessNetMedium, ChessNetFull
from my_torch.utils import load_model
from my_torch.utils.dataset import load_dataset


LABEL_NAMES = {
    0: "Nothing",
    1: "Check",
    2: "Checkmate",
    3: "Check White",
    4: "Check Black",
    5: "Checkmate White",
    6: "Checkmate Black",
}


def load_model_from_file(model_file):
    """Load model and create appropriate architecture"""
    state = load_model(model_file)

    # Determine model type from state
    num_classes = 3  # Default
    if 'fc4' in state:
        if 'parameters' in state['fc4'] and 'weight' in state['fc4']['parameters']:
            num_classes = state['fc4']['parameters']['weight'].shape[0]
    elif 'fc3' in state:
        if 'parameters' in state['fc3'] and 'weight' in state['fc3']['parameters']:
            num_classes = state['fc3']['parameters']['weight'].shape[0]

    # Create model
    input_size = 768
    if num_classes == 2:
        model = ChessNetSimple(input_size)
        model_name = "ChessNetSimple"
    elif num_classes == 3:
        model = ChessNetMedium(input_size)
        model_name = "ChessNetMedium"
    else:
        model = ChessNetFull(input_size)
        model_name = "ChessNetFull"

    # Load weights
    load_weights_to_model(model, state)
    model.eval()

    return model, model_name, num_classes


def load_weights_to_model(model, state):
    """Load weights from state dict to model"""
    for module_name, module_state in state.items():
        if module_name in ['class_name']:
            continue
        if module_name == 'parameters':
            for param_name, param_data in module_state.items():
                if param_name in model._parameters:
                    model._parameters[param_name].data = param_data
        elif module_name in model._modules:
            load_weights_to_module(model._modules[module_name], module_state)


def load_weights_to_module(module, state):
    """Recursively load weights to module"""
    if 'parameters' in state:
        for param_name, param_data in state['parameters'].items():
            if param_name in module._parameters:
                module._parameters[param_name].data = param_data


def evaluate_model(model, X, y, batch_size=100, verbose=False):
    """
    Evaluate model and return predictions + metrics

    Returns:
        predictions, accuracy, per_class_accuracy
    """
    model.eval()
    all_predictions = []
    correct = 0
    total = 0

    for i in range(0, len(X), batch_size):
        batch_X = X[i:i+batch_size]
        batch_y = y[i:i+batch_size]

        x_tensor = Tensor(batch_X)
        pred = model(x_tensor)

        pred_classes = np.argmax(pred.data, axis=1)
        all_predictions.extend(pred_classes)

        correct += np.sum(pred_classes == batch_y)
        total += len(batch_y)

        if verbose and (i // batch_size) % 10 == 0:
            print(f"  Processed {i}/{len(X)} samples...")

    accuracy = correct / total if total > 0 else 0
    predictions = np.array(all_predictions)

    # Per-class accuracy
    per_class_acc = {}
    for class_idx in np.unique(y):
        mask = y == class_idx
        class_correct = np.sum(predictions[mask] == y[mask])
        class_total = np.sum(mask)
        per_class_acc[class_idx] = class_correct / class_total if class_total > 0 else 0

    return predictions, accuracy, per_class_acc


def print_confusion_matrix(y_true, y_pred, num_classes):
    """Print confusion matrix"""
    confusion = np.zeros((num_classes, num_classes), dtype=int)

    for true_label, pred_label in zip(y_true, y_pred):
        if true_label < num_classes and pred_label < num_classes:
            confusion[true_label, pred_label] += 1

    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)
    print("Rows: True labels, Columns: Predicted labels\n")

    # Header
    header = "       "
    for i in range(num_classes):
        label = LABEL_NAMES.get(i, f"Class {i}")[:10]
        header += f"{label:>12}"
    print(header)
    print("-" * len(header))

    # Rows
    for i in range(num_classes):
        true_label = LABEL_NAMES.get(i, f"Class {i}")[:10]
        row = f"{true_label:>6} "
        for j in range(num_classes):
            row += f"{confusion[i, j]:>12}"
        print(row)

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model on test set',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('model_file', type=str,
                        help='Model file to evaluate')
    parser.add_argument('test_file', type=str,
                        help='Test dataset file')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Batch size for evaluation')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress')
    parser.add_argument('--confusion-matrix', action='store_true',
                        help='Print confusion matrix')

    args = parser.parse_args()

    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    print(f"Model: {args.model_file}")
    print(f"Test set: {args.test_file}")
    print()

    # Load model
    print("Loading model...")
    model, model_name, num_classes = load_model_from_file(args.model_file)
    print(f"  Model: {model_name}")
    print(f"  Classes: {num_classes}")
    print()

    # Load test data
    print("Loading test data...")
    X_test, y_test = load_dataset(args.test_file)
    print(f"  Samples: {len(X_test)}")
    print(f"  Label distribution: {dict(zip(*np.unique(y_test, return_counts=True)))}")
    print()

    # Evaluate
    print("Evaluating model...")
    predictions, accuracy, per_class_acc = evaluate_model(
        model, X_test, y_test,
        batch_size=args.batch_size,
        verbose=args.verbose
    )
    print()

    # Print results
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print()
    print("Per-Class Accuracy:")
    for class_idx, acc in per_class_acc.items():
        label = LABEL_NAMES.get(class_idx, f"Class {class_idx}")
        count = np.sum(y_test == class_idx)
        print(f"  {label:>15}: {acc:.4f} ({acc*100:.2f}%) - {count} samples")
    print("=" * 70)

    # Confusion matrix
    if args.confusion_matrix:
        print_confusion_matrix(y_test, predictions, num_classes)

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
