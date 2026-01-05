#!/usr/bin/env python3
"""
Hyperparameter search with Ray Tune + Optuna

pip install "ray[tune]" optuna
"""
import sys
import os
import argparse
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

import ray
from ray import tune
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch

from my_torch.tensor import Tensor
from my_torch.nn import CrossEntropyLoss, clip_grad_norm
from my_torch.optim import Adam, ReduceLROnPlateau
from my_torch.models.chess_net import FenSmall, FenMedium, FenLarge
from my_torch.utils.dataset import load_dataset
from my_torch.utils.dataloader import DataLoader

MODELS = {"small": FenSmall, "medium": FenMedium, "large": FenLarge}

# LR ranges per architecture
ARCH_CONFIG = {
    "small":  {"lr": (5e-3, 5e-2), "batch": [64, 128, 256]},    # Petit modele = LR plus grand
    "medium": {"lr": (1e-3, 3e-2), "batch": [64, 128, 256]},
    "large":  {"lr": (5e-4, 2e-2), "batch": [32, 64, 128]}
}

def train_model(config, arch, X_train, y_train, X_val, y_val, epochs):
    """Training function for Ray Tune"""
    model = MODELS[arch]()
    optimizer = Adam(list(model.parameters()), lr=config["lr"])
    loss_fn = CrossEntropyLoss(from_logits=False)
    loader = DataLoader(X_train, y_train, batch_size=config["batch_size"], shuffle=True)
    
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in loader:
            pred = model.forward(Tensor(X))
            loss = loss_fn.forward(pred, Tensor(y))
            total_loss += loss.data
            model.backward(loss_fn.backward())
            if config["clip_grad"] > 0:
                clip_grad_norm(model.parameters(), max_norm=config["clip_grad"])
            optimizer.step()
            optimizer.zero_grad()
        
        model.eval()
        pred = model.forward(Tensor(X_val))
        acc = float(np.mean(np.argmax(pred.data, axis=1) == y_val))
        avg_loss = total_loss / len(loader)
        
        if acc > best_acc:
            best_acc = acc
        
        # Report to Ray Tune
        tune.report({"accuracy": acc, "loss": float(avg_loss), "best_acc": best_acc})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples", type=int, default=15000)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"params_{args.arch}.json"

    print("Loading data...")
    X, y = load_dataset("dataset/train.txt")
    if len(X) > args.samples:
        idx = np.random.choice(len(X), args.samples, replace=False)
        X, y = X[idx], y[idx]
    
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    # Initialize Ray
    ray.init(ignore_reinit_error=True, num_cpus=args.cpus)

    # Get config for architecture
    arch_cfg = ARCH_CONFIG[args.arch]
    
    # Search space (removed patience, simplified)
    search_space = {
        "lr": tune.loguniform(arch_cfg["lr"][0], arch_cfg["lr"][1]),
        "batch_size": tune.choice(arch_cfg["batch"]),
        "clip_grad": tune.uniform(0.5, 2.0),
    }

    # Initial good params to evaluate first (must match search space!)
    initial_params = [
        {"lr": 0.01, "batch_size": arch_cfg["batch"][0], "clip_grad": 1.0},
    ]

    # OptunaSearch with initial params
    searcher = OptunaSearch(points_to_evaluate=initial_params)
    algo = ConcurrencyLimiter(searcher, max_concurrent=args.cpus)

    print(f"\nSearching hyperparams for {args.arch}...")
    print(f"LR range: {arch_cfg['lr']}")
    print(f"Batch sizes: {arch_cfg['batch']}")
    print(f"Trials: {args.trials}, Epochs: {args.epochs}")

    # Run tuning
    tuner = tune.Tuner(
        tune.with_parameters(
            train_model, 
            arch=args.arch, 
            X_train=X_train, 
            y_train=y_train, 
            X_val=X_val, 
            y_val=y_val, 
            epochs=args.epochs
        ),
        tune_config=tune.TuneConfig(
            metric="accuracy",
            mode="max",
            search_alg=algo,
            num_samples=args.trials
        ),
        param_space=search_space
    )
    results = tuner.fit()

    # Get best result
    best = results.get_best_result()
    best_config = best.config
    best_acc = best.metrics.get("best_acc", 0)

    print(f"\n{'='*60}")
    print(f"Best accuracy: {best_acc:.4f}")
    print(f"Best config: {best_config}")
    print(f"{'='*60}")

    # Save params
    with open(args.output, "w") as f:
        json.dump(best_config, f, indent=2)
    print(f"Saved: {args.output}")

    ray.shutdown()

if __name__ == "__main__":
    main()
