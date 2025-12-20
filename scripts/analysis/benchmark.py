#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark Visualization - Compare training runs

Usage:
    ./benchmark.py                    # Compare all logs
    ./benchmark.py log1.json log2.json  # Compare specific logs
    ./benchmark.py --model little     # Compare all 'little' model logs
"""

import sys
import os
import argparse
import json

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.utils import load_log, list_logs

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('TkAgg')  # or 'Qt5Agg' depending on your system
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Install with: pip install matplotlib")


def plot_training_curves(logs, metric='val_acc', title=None, save_path=None):
    """
    Plot training curves for multiple runs

    Args:
        logs: List of log dictionaries
        metric: Metric to plot ('train_loss', 'train_acc', 'val_loss', 'val_acc')
        title: Plot title
        save_path: Path to save figure (optional)
    """
    if not HAS_MATPLOTLIB:
        print("Cannot plot: matplotlib not installed")
        return

    plt.figure(figsize=(12, 6))

    for log in logs:
        model_name = log['model_name']
        metrics = log['metrics']

        if metric in metrics and metrics[metric]:
            epochs = metrics.get('epochs', list(range(1, len(metrics[metric]) + 1)))
            plt.plot(epochs, metrics[metric], marker='o', label=model_name, linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.title(title or f'Training Comparison - {metric.replace("_", " ").title()}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")

    plt.show()


def plot_comparison_dashboard(logs, save_dir='benchmarks'):
    """
    Create a dashboard with multiple comparison plots

    Args:
        logs: List of log dictionaries
        save_dir: Directory to save plots
    """
    if not HAS_MATPLOTLIB:
        print("Cannot create dashboard: matplotlib not installed")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Create 2x2 dashboard
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training Benchmark Dashboard', fontsize=16, fontweight='bold')

    metrics_to_plot = [
        ('train_loss', 'Training Loss'),
        ('train_acc', 'Training Accuracy'),
        ('val_loss', 'Validation Loss'),
        ('val_acc', 'Validation Accuracy')
    ]

    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]

        for log in logs:
            model_name = log['model_name']
            metrics = log['metrics']

            if metric in metrics and metrics[metric]:
                epochs = metrics.get('epochs', list(range(1, len(metrics[metric]) + 1)))
                ax.plot(epochs, metrics[metric], marker='o', label=model_name, linewidth=2, markersize=4)

        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'training_dashboard.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved dashboard to {save_path}")

    plt.show()


def print_comparison_table(logs):
    """Print comparison table of all training runs"""

    print("\n" + "="*120)
    print("TRAINING COMPARISON TABLE")
    print("="*120)

    # Header
    header = f"{'Model':<30} {'Epochs':<8} {'Time':<12} {'Final Train Acc':<16} {'Best Val Acc':<16} {'Config':<30}"
    print(header)
    print("-"*120)

    for log in logs:
        model_name = log['model_name']
        config = log.get('config', {})
        metrics = log['metrics']

        # Extract data
        epochs = len(metrics.get('epochs', []))
        train_time = log.get('training_time', 0)
        hours = int(train_time // 3600)
        minutes = int((train_time % 3600) // 60)
        time_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"

        train_acc = metrics.get('train_acc', [])
        final_train_acc = train_acc[-1] if train_acc else 0

        val_acc = metrics.get('val_acc', [])
        best_val_acc = max(val_acc) if val_acc else 0

        # Config summary
        lr = config.get('learning_rate', 'N/A')
        batch_size = config.get('batch_size', 'N/A')
        config_str = f"lr={lr}, bs={batch_size}"

        # Print row
        row = f"{model_name:<30} {epochs:<8} {time_str:<12} {final_train_acc:<16.4f} {best_val_acc:<16.4f} {config_str:<30}"
        print(row)

    print("="*120 + "\n")


def analyze_best_model(logs):
    """Find and analyze the best performing model"""

    if not logs:
        print("No logs to analyze")
        return

    # Find best model by validation accuracy
    best_log = max(logs, key=lambda l: max(l['metrics'].get('val_acc', [0])))

    model_name = best_log['model_name']
    config = best_log.get('config', {})
    metrics = best_log['metrics']

    val_acc = metrics.get('val_acc', [])
    best_val_acc = max(val_acc)
    best_epoch = val_acc.index(best_val_acc) + 1

    print("\n" + "="*70)
    print("BEST MODEL ANALYSIS")
    print("="*70)
    print(f"Model: {model_name}")
    print(f"Best Validation Accuracy: {best_val_acc:.4f} (at epoch {best_epoch})")
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark and visualize training runs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare all training runs
  ./benchmark.py

  # Compare specific logs
  ./benchmark.py logs/little_adam_20241216.json logs/medium_adam_20241216.json

  # Filter by model type
  ./benchmark.py --model little

  # Create dashboard
  ./benchmark.py --dashboard

  # Plot specific metric
  ./benchmark.py --metric val_acc
        """
    )

    parser.add_argument('logs', nargs='*', help='Specific log files to compare')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory containing logs')
    parser.add_argument('--model', type=str, default=None,
                        help='Filter by model name (e.g., "little", "medium")')
    parser.add_argument('--metric', type=str, default='val_acc',
                        choices=['train_loss', 'train_acc', 'val_loss', 'val_acc'],
                        help='Metric to plot')
    parser.add_argument('--dashboard', action='store_true',
                        help='Create complete dashboard')
    parser.add_argument('--save', type=str, default=None,
                        help='Save plots to directory')
    parser.add_argument('--no-plot', action='store_true',
                        help='Only print table, no plots')

    args = parser.parse_args()

    print("="*70)
    print("MY_TORCH BENCHMARK")
    print("="*70)

    # Load logs
    if args.logs:
        # Load specific logs
        log_files = args.logs
    else:
        # Load all logs from directory
        log_files = list_logs(args.log_dir)

    if not log_files:
        print(f"\nNo log files found in {args.log_dir}/")
        print("Train a model first with: ./train.py --model little")
        return 1

    print(f"\nFound {len(log_files)} log files")

    # Load log data
    logs = []
    for filepath in log_files:
        try:
            log = load_log(filepath)

            # Filter by model if requested
            if args.model and args.model.lower() not in log['model_name'].lower():
                continue

            logs.append(log)
            print(f"  ✓ {os.path.basename(filepath)}")
        except Exception as e:
            print(f"  ✗ {os.path.basename(filepath)}: {e}")

    if not logs:
        print(f"\nNo logs match the filter criteria")
        return 1

    print(f"\nComparing {len(logs)} training runs")

    # Print comparison table
    print_comparison_table(logs)

    # Analyze best model
    analyze_best_model(logs)

    # Plot
    if not args.no_plot:
        if HAS_MATPLOTLIB:
            if args.dashboard:
                save_dir = args.save or 'benchmarks'
                plot_comparison_dashboard(logs, save_dir=save_dir)
            else:
                save_path = None
                if args.save:
                    os.makedirs(args.save, exist_ok=True)
                    save_path = os.path.join(args.save, f'{args.metric}_comparison.png')

                plot_training_curves(
                    logs,
                    metric=args.metric,
                    title=f'Model Comparison - {args.metric.replace("_", " ").title()}',
                    save_path=save_path
                )
        else:
            print("\nInstall matplotlib to see plots: pip install matplotlib")

    print("\n" + "="*70)
    print("BENCHMARK COMPLETE!")
    print("="*70)

    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
