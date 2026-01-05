#!/usr/bin/env python3
import sys
import os
import argparse
import json
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from tqdm import tqdm

from my_torch.tensor import Tensor
from my_torch.nn import CrossEntropyLoss, clip_grad_norm
from my_torch.optim import Adam, ReduceLROnPlateau
from my_torch.models.chess_net import FenSmall, FenMedium, FenLarge
from my_torch.utils.dataset import load_dataset
from my_torch.utils.dataloader import DataLoader
from my_torch.utils.save_load import save_model, load_model

MODELS = {"small": FenSmall, "medium": FenMedium, "large": FenLarge}

def train_epoch(model, loader, optimizer, loss_fn, epoch, epochs, clip_grad=1.0):
    model.train()
    total_loss = 0
    samples = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
    for X, y in pbar:
        pred = model.forward(Tensor(X))
        loss = loss_fn.forward(pred, Tensor(y))
        total_loss += loss.data
        samples += len(X)
        model.backward(loss_fn.backward())
        
        # Gradient clipping
        if clip_grad > 0:
            clip_grad_norm(model.parameters(), max_norm=clip_grad)
        
        optimizer.step()
        optimizer.zero_grad()
        pbar.set_postfix(loss=f"{loss.data:.4f}", samples=samples)
    return total_loss / len(loader), samples

def evaluate(model, X, y):
    model.eval()
    pred = model.forward(Tensor(X))
    return np.mean(np.argmax(pred.data, axis=1) == y)

def save_log(log, arch):
    os.makedirs("logs", exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = f"logs/{arch}_{ts}.json"
    clean_log = {}
    for k, v in log.items():
        if isinstance(v, (np.integer, np.floating)):
            clean_log[k] = float(v)
        elif isinstance(v, list):
            clean_log[k] = [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in v]
        else:
            clean_log[k] = v
    with open(path, "w") as f:
        json.dump(clean_log, f, indent=2)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip-grad", type=float, default=1.0, help="Gradient clipping (0=disabled)")
    parser.add_argument("--patience", type=int, default=5, help="LR scheduler patience")
    parser.add_argument("--params", type=str)
    parser.add_argument("--resume", type=str, help="Resume from saved model")

    parser.add_argument("--save", type=str)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    if args.params and os.path.exists(args.params):
        with open(args.params) as f:
            p = json.load(f)
        args.lr = p.get("lr", args.lr)
        args.batch = p.get("batch_size", args.batch)
        args.clip_grad = p.get("clip_grad", args.clip_grad)
        args.patience = p.get("patience", args.patience)
        print(f"Params: lr={args.lr:.6f}, batch={args.batch}, clip_grad={args.clip_grad:.2f}, patience={args.patience}")

    print("Loading...")
    X_train, y_train = load_dataset("dataset/train.txt")
    X_test, y_test = load_dataset("dataset/test.txt")
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    model = MODELS[args.arch]()
    
    # Resume from saved model
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from: {args.resume}")
        state = load_model(args.resume)
        # Load weights from saved state
        def load_weights(module, state):
            for name, param in state.get('parameters', {}).items():
                if name in module._parameters and param is not None:
                    module._parameters[name].data = param
            for name, substate in state.items():
                if name not in ['class_name', 'parameters'] and isinstance(substate, dict):
                    if name in module._modules:
                        load_weights(module._modules[name], substate)
        load_weights(model, state)
        print("Weights loaded!")
    
    params_count = sum(int(np.prod(p.data.shape)) for p in model.parameters())
    print(f"Model: {args.arch} ({params_count:,} params)")

    optimizer = Adam(list(model.parameters()), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=args.patience)
    loss_fn = CrossEntropyLoss(from_logits=False)  # Models already have Softmax!
    loader = DataLoader(X_train, y_train, batch_size=args.batch, shuffle=True)

    log = {"arch": args.arch, "epochs": [], "losses": [], "accs": [], "lrs": [], 
           "params": params_count, "train_size": len(X_train), "test_size": len(X_test), 
           "clip_grad": args.clip_grad, "patience": args.patience, "lr_init": args.lr, "batch": args.batch,
           "start": time.time()}
    best_acc = 0
    best_loss = float('inf')
    
    # Load previous best from latest log when resuming
    if args.resume:
        import glob
        logs = sorted(glob.glob(f"logs/{args.arch}_*.json"), reverse=True)
        if logs:
            try:
                with open(logs[0]) as f:
                    prev_log = json.load(f)
                best_acc = prev_log.get("best_acc", 0)
                print(f"Previous best: {best_acc:.4f} (from {os.path.basename(logs[0])})")
            except:
                pass

    # Live visualization setup
    if args.visualize:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        plt.ion()
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(f"{args.arch} - Training...")

    for epoch in range(1, args.epochs + 1):
        loss, samples = train_epoch(model, loader, optimizer, loss_fn, epoch, args.epochs, args.clip_grad)
        acc = evaluate(model, X_test, y_test)
        
        # LR scheduler step
        scheduler.step(acc)
        
        log["epochs"].append(epoch)
        log["losses"].append(float(loss))
        log["accs"].append(float(acc))
        log["lrs"].append(float(scheduler.get_lr()))
        
        if loss < best_loss:
            best_loss = loss
        
        print(f"Epoch {epoch}/{args.epochs} | loss: {loss:.4f} | acc: {acc:.4f} | lr: {scheduler.get_lr():.6f}")
        
        if acc > best_acc:
            best_acc = acc
            if args.save:
                save_model(model, args.save)
                print(f"  -> Saved: {args.save}")

        # Live update plots
        if args.visualize:
            for ax in axes:
                ax.clear()
            axes[0].plot(log["epochs"], log["losses"], 'b-o', markersize=3)
            axes[0].set_title(f"Loss: {loss:.4f}"); axes[0].grid(True)
            axes[1].plot(log["epochs"], log["accs"], 'g-o', markersize=3)
            axes[1].set_title(f"Accuracy: {acc:.4f}"); axes[1].grid(True)
            axes[2].plot(log["epochs"], log["lrs"], 'r-o', markersize=3)
            axes[2].set_title(f"LR: {scheduler.get_lr():.6f}"); axes[2].grid(True)
            fig.suptitle(f"{args.arch} - Epoch {epoch}/{args.epochs} - Best: {best_acc:.4f}")
            plt.tight_layout()
            plt.pause(0.1)

    log["time"] = time.time() - log["start"]
    log["best_acc"] = float(best_acc)
    log["best_loss"] = float(best_loss)
    log["final_loss"] = float(log["losses"][-1])
    log["final_acc"] = float(log["accs"][-1])
    if args.save:
        log["model_file"] = args.save
    log_path = save_log(log, args.arch)
    
    print(f"\nBest: {best_acc:.4f} | Time: {log['time']:.1f}s")
    print(f"Log: {log_path}")
    if args.save:
        print(f"Model: {args.save}")

    if args.visualize:
        plt.ioff()
        fig.suptitle(f"{args.arch} - Best: {best_acc:.4f} - DONE")
        plt.savefig(f"logs/{args.arch}_plot.png")
        print(f"Plot: logs/{args.arch}_plot.png")
        print("Close window to exit...")
        plt.show()

if __name__ == "__main__":
    main()
