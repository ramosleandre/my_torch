#!/usr/bin/env python3
"""
Pre-augment dataset and save to file.
This creates real new data points, not on-the-fly augmentation.
"""
import sys
import os
import argparse
import random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Label swap for color inversion (Check White <-> Check Black, etc.)
LABEL_SWAP = {
    "Nothing": "Nothing",
    "Check White": "Check Black",
    "Check Black": "Check White",
    "Checkmate White": "Checkmate Black",
    "Checkmate Black": "Checkmate White",
}

def flip_fen_horizontal(fen_parts):
    """
    Flip board horizontally (a1 <-> h1).
    Only affects the board part, not the label.
    """
    board = fen_parts[0]
    rows = board.split('/')
    flipped_rows = []
    for row in rows:
        # Expand row to 8 chars
        expanded = ""
        for char in row:
            if char.isdigit():
                expanded += "." * int(char)
            else:
                expanded += char
        # Reverse
        reversed_row = expanded[::-1]
        # Compress back
        compressed = ""
        count = 0
        for char in reversed_row:
            if char == '.':
                count += 1
            else:
                if count > 0:
                    compressed += str(count)
                    count = 0
                compressed += char
        if count > 0:
            compressed += str(count)
        flipped_rows.append(compressed)
    
    new_fen = '/'.join(flipped_rows)
    return [new_fen] + fen_parts[1:6]  # Keep other FEN parts

def invert_fen_colors(fen_parts):
    """
    Rotate 180° and swap piece colors.
    Gives the position from the other player's perspective.
    """
    board = fen_parts[0]
    rows = board.split('/')
    
    inverted_rows = []
    for row in reversed(rows):
        # Expand, reverse, swap colors
        expanded = ""
        for char in row:
            if char.isdigit():
                expanded += "." * int(char)
            else:
                expanded += char
        reversed_row = expanded[::-1]
        
        # Swap colors
        swapped = ""
        for char in reversed_row:
            if char.isupper():
                swapped += char.lower()
            elif char.islower():
                swapped += char.upper()
            else:
                swapped += char
        
        # Compress
        compressed = ""
        count = 0
        for char in swapped:
            if char == '.':
                count += 1
            else:
                if count > 0:
                    compressed += str(count)
                    count = 0
                compressed += char
        if count > 0:
            compressed += str(count)
        inverted_rows.append(compressed)
    
    new_fen = '/'.join(inverted_rows)
    
    # Swap side to move
    side = fen_parts[1]
    new_side = 'b' if side == 'w' else 'w'
    
    return [new_fen, new_side] + fen_parts[2:6]

def augment_line(line, mode):
    """
    Augment a single line.
    Returns list of augmented lines.
    """
    parts = line.strip().split()
    if len(parts) < 7:
        return [line]
    
    fen_parts = parts[:6]
    label = ' '.join(parts[6:])
    
    results = [line]  # Always include original
    
    if mode in ['flip', 'both']:
        flipped = flip_fen_horizontal(fen_parts)
        results.append(' '.join(flipped) + ' ' + label)
    
    if mode in ['invert', 'both']:
        inverted = invert_fen_colors(fen_parts)
        new_label = LABEL_SWAP.get(label, label)
        results.append(' '.join(inverted) + ' ' + new_label)
    
    if mode == 'both':
        # Flip + Invert
        flipped = flip_fen_horizontal(fen_parts)
        inverted = invert_fen_colors(flipped)
        new_label = LABEL_SWAP.get(label, label)
        results.append(' '.join(inverted) + ' ' + new_label)
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["flip", "invert", "both"], default="both",
                        help="flip (x2), invert (x2), both (x4)")
    args = parser.parse_args()

    for name in ["train", "test"]:
        path = f"dataset/{name}.txt"
        if not os.path.exists(path):
            print(f"Not found: {path}")
            continue
        
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        
        original = len(lines)
        augmented = []
        
        for line in lines:
            augmented.extend(augment_line(line, args.mode))
        
        random.shuffle(augmented)
        
        with open(path, "w") as f:
            f.write("\n".join(augmented))
        
        factor = {"flip": 2, "invert": 2, "both": 4}[args.mode]
        print(f"{name}: {original:,} -> {len(augmented):,} (x{factor})")

if __name__ == "__main__":
    main()
