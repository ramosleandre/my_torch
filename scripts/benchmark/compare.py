#!/usr/bin/env python3
import sys
import os
import argparse
import json
import glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def load_latest_log(arch):
    pattern = f"logs/{arch}_*.json"
    files = sorted(glob.glob(pattern), reverse=True)
    if files:
        with open(files[0]) as f:
            log = json.load(f)
        log["file"] = files[0]
        return log
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=["small", "medium", "large"])
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    logs = {}
    for arch in args.archs:
        log = load_latest_log(arch)
        if log:
            logs[arch] = log

    if not logs:
        print("No logs found in logs/")
        return

    # Table
    print("\n" + "=" * 100)
    print(f"{'Arch':<8} {'Params':<12} {'Time':<8} {'Train':<10} {'Test':<10} {'Best Acc':<10} {'Final Acc':<10} {'Best Loss':<10} {'Final Loss':<10}")
    print("=" * 100)
    
    for arch, log in logs.items():
        params = f"{log.get('params', 0):,}"
        time_s = f"{log.get('time', 0):.0f}s"
        train = f"{log.get('train_size', 0):,}"
        test = f"{log.get('test_size', 0):,}"
        best_acc = f"{log.get('best_acc', 0):.4f}"
        final_acc = f"{log.get('final_acc', 0):.4f}"
        best_loss = f"{log.get('best_loss', 0):.4f}"
        final_loss = f"{log.get('final_loss', 0):.4f}"
        print(f"{arch:<8} {params:<12} {time_s:<8} {train:<10} {test:<10} {best_acc:<10} {final_acc:<10} {best_loss:<10} {final_loss:<10}")
    
    print("=" * 100)

    # Plot
    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        for arch, log in logs.items():
            epochs = log.get("epochs", list(range(1, len(log.get("losses", [])) + 1)))
            axes[0, 0].plot(epochs, log.get("losses", []), label=arch)
            axes[0, 1].plot(epochs, log.get("accs", []), label=arch)
            axes[1, 0].plot(epochs, log.get("lrs", []), label=arch)
        
        axes[0, 0].set_title("Loss"); axes[0, 0].legend(); axes[0, 0].grid(True)
        axes[0, 1].set_title("Accuracy"); axes[0, 1].legend(); axes[0, 1].grid(True)
        axes[1, 0].set_title("Learning Rate"); axes[1, 0].legend(); axes[1, 0].grid(True)
        
        # Summary table in subplot
        axes[1, 1].axis('off')
        table_data = []
        for arch, log in logs.items():
            table_data.append([
                arch,
                f"{log.get('params', 0):,}",
                f"{log.get('best_acc', 0):.4f}",
                f"{log.get('time', 0):.0f}s"
            ])
        table = axes[1, 1].table(cellText=table_data, colLabels=['Arch', 'Params', 'Best Acc', 'Time'], loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 1.5)
        
        plt.tight_layout()
        plt.savefig("logs/comparison.png")
        print("\nPlot: logs/comparison.png")
        plt.show()

if __name__ == "__main__":
    main()
