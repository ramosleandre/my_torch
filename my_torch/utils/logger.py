# -*- coding: utf-8 -*-
"""
Training Logger - Save metrics for benchmarking
"""

import os
import json
import time
from datetime import datetime


class TrainingLogger:
    """
    Logger to track training metrics and save them for later analysis

    Usage:
        logger = TrainingLogger('my_model', log_dir='logs/')
        logger.log_epoch(epoch=1, train_loss=0.5, train_acc=0.8, val_loss=0.6, val_acc=0.75)
        logger.save()
    """

    def __init__(self, model_name, log_dir='logs', config=None):
        """
        Args:
            model_name: Name of the model being trained
            log_dir: Directory to save logs
            config: Dict of hyperparameters/config
        """
        self.model_name = model_name
        self.log_dir = log_dir
        self.config = config or {}

        # Create log directory
        os.makedirs(log_dir, exist_ok=True)

        # Training metadata
        self.start_time = time.time()
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Metrics storage
        self.epochs = []
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.learning_rates = []

        # Additional metrics
        self.extra_metrics = {}

    def log_epoch(self, epoch, train_loss=None, train_acc=None,
                  val_loss=None, val_acc=None, lr=None, **kwargs):
        """
        Log metrics for one epoch

        Args:
            epoch: Epoch number
            train_loss: Training loss
            train_acc: Training accuracy
            val_loss: Validation loss
            val_acc: Validation accuracy
            lr: Learning rate
            **kwargs: Additional metrics to log
        """
        self.epochs.append(epoch)

        if train_loss is not None:
            self.train_losses.append(float(train_loss))
        if train_acc is not None:
            self.train_accs.append(float(train_acc))
        if val_loss is not None:
            self.val_losses.append(float(val_loss))
        if val_acc is not None:
            self.val_accs.append(float(val_acc))
        if lr is not None:
            self.learning_rates.append(float(lr))

        # Log extra metrics
        for key, value in kwargs.items():
            if key not in self.extra_metrics:
                self.extra_metrics[key] = []
            self.extra_metrics[key].append(float(value))

    def get_filepath(self):
        """Get the filepath for this log"""
        filename = f"{self.model_name}_{self.timestamp}.json"
        return os.path.join(self.log_dir, filename)

    def save(self):
        """Save logs to JSON file"""
        elapsed_time = time.time() - self.start_time

        log_data = {
            'model_name': self.model_name,
            'timestamp': self.timestamp,
            'config': self.config,
            'training_time': elapsed_time,
            'metrics': {
                'epochs': self.epochs,
                'train_loss': self.train_losses,
                'train_acc': self.train_accs,
                'val_loss': self.val_losses,
                'val_acc': self.val_accs,
                'learning_rate': self.learning_rates,
                **self.extra_metrics
            }
        }

        filepath = self.get_filepath()
        with open(filepath, 'w') as f:
            json.dump(log_data, f, indent=2)

        return filepath

    def print_summary(self):
        """Print training summary"""
        elapsed_time = time.time() - self.start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)

        print("\n" + "="*60)
        print(f"TRAINING SUMMARY - {self.model_name}")
        print("="*60)
        print(f"Total epochs: {len(self.epochs)}")
        print(f"Training time: {hours}h {minutes}m {seconds}s")

        if self.train_losses:
            print(f"\nFinal train loss: {self.train_losses[-1]:.4f}")
        if self.train_accs:
            print(f"Final train acc:  {self.train_accs[-1]:.4f}")
        if self.val_losses:
            print(f"\nFinal val loss:   {self.val_losses[-1]:.4f}")
        if self.val_accs:
            print(f"Final val acc:    {self.val_accs[-1]:.4f}")
            print(f"Best val acc:     {max(self.val_accs):.4f} (epoch {self.val_accs.index(max(self.val_accs))+1})")

        print("="*60 + "\n")


def load_log(filepath):
    """
    Load a training log from file

    Args:
        filepath: Path to log file

    Returns:
        Dictionary with log data
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def list_logs(log_dir='logs'):
    """
    List all available logs

    Args:
        log_dir: Directory containing logs

    Returns:
        List of log filepaths
    """
    if not os.path.exists(log_dir):
        return []

    logs = []
    for filename in os.listdir(log_dir):
        if filename.endswith('.json'):
            logs.append(os.path.join(log_dir, filename))

    return sorted(logs)
