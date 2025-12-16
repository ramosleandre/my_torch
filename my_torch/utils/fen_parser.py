# -*- coding: utf-8 -*-
"""
FEN (Forsyth-Edwards Notation) Parser
"""

import numpy as np


PIECE_TO_INT = {
    'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,  # White
    'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6,  # Black
}


def fen_to_tensor(fen_string):
    """
    Convert FEN string to tensor representation

    Args:
        fen_string: FEN notation string

    Returns:
        numpy array of shape (768,) - 8x8x12 planes flattened
        Each plane represents one piece type (6 white + 6 black)
    """
    # Parse FEN string
    parts = fen_string.strip().split()
    board_fen = parts[0] if parts else fen_string.strip()

    # Create 8x8 board
    board = np.zeros((8, 8), dtype=np.float32)

    rows = board_fen.split('/')
    for i, row in enumerate(rows):
        col = 0
        for char in row:
            if char.isdigit():
                col += int(char)
            else:
                if char in PIECE_TO_INT:
                    board[i, col] = PIECE_TO_INT[char]
                col += 1

    # Convert to 12-plane representation (one-hot encoding per piece type)
    planes = np.zeros((12, 8, 8), dtype=np.float32)

    for i in range(8):
        for j in range(8):
            piece = board[i, j]
            if piece != 0:
                if piece > 0:  # White
                    plane_idx = int(piece) - 1
                else:  # Black
                    plane_idx = 6 + abs(int(piece)) - 1
                planes[plane_idx, i, j] = 1.0

    # Flatten to 768-dimensional vector
    return planes.reshape(-1)


def fen_to_simple_tensor(fen_string):
    """
    Simpler representation - just 8x8 board flattened (64 dims)

    Args:
        fen_string: FEN notation string

    Returns:
        numpy array of shape (64,)
    """
    parts = fen_string.strip().split()
    board_fen = parts[0] if parts else fen_string.strip()

    board = np.zeros((8, 8), dtype=np.float32)

    rows = board_fen.split('/')
    for i, row in enumerate(rows):
        col = 0
        for char in row:
            if char.isdigit():
                col += int(char)
            else:
                if char in PIECE_TO_INT:
                    board[i, col] = PIECE_TO_INT[char]
                col += 1

    return board.reshape(-1)
