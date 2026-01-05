#!/usr/bin/env python3
import os
import random
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=float, default=0.8)
    args = parser.parse_args()

    lines = []
    for folder in ["check", "checkmate", "nothing"]:
        path = f"dataset/{folder}"
        count = 0
        for f in os.listdir(path):
            with open(f"{path}/{f}") as fp:
                for line in fp:
                    if line.strip():
                        lines.append(line.strip())
                        count += 1
        print(f"{folder}: {count}")

    print(f"Total: {len(lines)}")

    random.shuffle(lines)
    idx = int(len(lines) * args.split)

    with open("dataset/train.txt", "w") as f:
        f.write("\n".join(lines[:idx]))
    with open("dataset/test.txt", "w") as f:
        f.write("\n".join(lines[idx:]))

    print(f"Train: {idx}, Test: {len(lines)-idx}")

if __name__ == "__main__":
    main()
