#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare dataset - Concatenate all dataset files
"""

import os


def merge_files(output_file, label):
    """Merge all files from a directory with a label"""
    base_dir = "dataset"
    label_dir = os.path.join(base_dir, label.lower())

    if not os.path.exists(label_dir):
        print(f"Directory {label_dir} not found")
        return 0

    count = 0
    with open(output_file, 'a') as out:
        for filename in os.listdir(label_dir):
            if filename.endswith('.txt'):
                filepath = os.path.join(label_dir, filename)
                print(f"Processing {filepath}...")
                with open(filepath, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            out.write(line + '\n')
                            count += 1

    return count


def main():
    print("Preparing dataset...")

    # Clear output file
    with open('dataset_full.txt', 'w') as f:
        pass

    # Merge all categories
    total = 0
    for category in ['checkmate', 'check', 'nothing']:
        count = merge_files('dataset_full.txt', category)
        print(f"{category}: {count} samples")
        total += count

    print(f"\nTotal: {total} samples")
    print("Dataset saved to: dataset_full.txt")

    # Split train/test (80/20)
    with open('dataset_full.txt', 'r') as f:
        lines = f.readlines()

    import random
    random.shuffle(lines)

    split = int(0.8 * len(lines))
    train = lines[:split]
    test = lines[split:]

    with open('dataset_train.txt', 'w') as f:
        f.writelines(train)

    with open('dataset_test.txt', 'w') as f:
        f.writelines(test)

    print(f"Train: {len(train)} samples (dataset_train.txt)")
    print(f"Test: {len(test)} samples (dataset_test.txt)")


if __name__ == '__main__':
    main()
