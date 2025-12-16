# -*- coding: utf-8 -*-
"""
Dataset loader
"""

import numpy as np
from .fen_parser import fen_to_tensor, fen_to_simple_tensor


LABEL_MAP = {
    'Nothing': 0,
    'Check': 1,
    'Checkmate': 2,
    'Check White': 1,
    'Check Black': 1,
    'Checkmate White': 2,
    'Checkmate Black': 2,
}


def load_dataset(filepath, simple=False):
    """
    Load dataset from file

    Args:
        filepath: Path to dataset file
        simple: If True, use simple 64-dim representation

    Returns:
        X: numpy array of inputs
        y: numpy array of labels
    """
    X = []
    y = []

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # FEN format: "board side castling en_passant halfmove fullmove LABEL"
            # Split by space and take last 1 or 2 parts as label
            parts = line.split()
            if len(parts) < 7:
                continue

            # FEN is first 6 parts (board side castling en_passant halfmove fullmove)
            fen = ' '.join(parts[:6])
            # Label is everything after
            label = ' '.join(parts[6:]) if len(parts) > 6 else 'Nothing'

            # Parse FEN
            if simple:
                tensor = fen_to_simple_tensor(fen)
            else:
                tensor = fen_to_tensor(fen)

            # Parse label
            label_idx = parse_label(label)

            X.append(tensor)
            y.append(label_idx)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def parse_label(label_str):
    """Parse label string to integer"""
    label_str = label_str.strip()

    # Try exact match first
    if label_str in LABEL_MAP:
        return LABEL_MAP[label_str]

    # Try case-insensitive
    for key, value in LABEL_MAP.items():
        if key.lower() == label_str.lower():
            return value

    # Default to Nothing
    return 0


def load_predict_dataset(filepath, simple=False):
    """
    Load dataset for prediction (no labels)

    Args:
        filepath: Path to dataset file
        simple: If True, use simple 64-dim representation

    Returns:
        X: numpy array of inputs
        fens: list of original FEN strings
    """
    X = []
    fens = []

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # FEN format: "board side castling en_passant halfmove fullmove"
            parts = line.split()
            if len(parts) < 6:
                continue

            fen = ' '.join(parts[:6])

            # Parse FEN
            if simple:
                tensor = fen_to_simple_tensor(fen)
            else:
                tensor = fen_to_tensor(fen)

            X.append(tensor)
            fens.append(fen)

    return np.array(X, dtype=np.float32), fens
