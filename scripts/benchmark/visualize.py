#!/usr/bin/env python3
import sys
import os
import argparse
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", help="Path to log file (logs/*.json)")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        print(f"Not found: {args.log}")
        return
    
    with open(args.log) as f:
        log = json.load(f)
    
    print(f"Log: {args.log}")
    print(f"Arch: {log.get('arch')}")
    print(f"Params: {log.get('params', 0):,}")
    print(f"Train: {log.get('train_size', 0):,}")
    print(f"Test: {log.get('test_size', 0):,}")
    print(f"Time: {log.get('time', 0):.1f}s")
    print(f"Best Acc: {log.get('best_acc', 0):.4f}")
    print(f"Final Acc: {log.get('final_acc', 0):.4f}")
    print(f"Best Loss: {log.get('best_loss', 0):.4f}")
    print(f"Final Loss: {log.get('final_loss', 0):.4f}")
    if log.get('model_file'):
        print(f"Model: {log.get('model_file')}")

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    epochs = log.get("epochs", list(range(1, len(log.get("losses", [])) + 1)))
    axes[0].plot(epochs, log.get("losses", []), 'b-o', markersize=3)
    axes[0].set_title("Loss"); axes[0].grid(True); axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, log.get("accs", []), 'g-o', markersize=3)
    axes[1].set_title("Accuracy"); axes[1].grid(True); axes[1].set_xlabel("Epoch")
    axes[2].plot(epochs, log.get("lrs", []), 'r-o', markersize=3)
    axes[2].set_title("Learning Rate"); axes[2].grid(True); axes[2].set_xlabel("Epoch")
    
    plt.suptitle(f"{log.get('arch', 'model')} - Best: {log.get('best_acc', 0):.4f}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
