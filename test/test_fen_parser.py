#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.utils.fen_parser import fen_to_tensor, fen_to_simple_tensor, PIECE_TO_INT


class TestFenToTensor(unittest.TestCase):

    def test_initial_position_shape(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = fen_to_tensor(fen)
        self.assertEqual(tensor.shape, (768,))

    def test_initial_position_dtype(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = fen_to_tensor(fen)
        self.assertEqual(tensor.dtype, np.float32)

    def test_empty_board(self):
        fen = "8/8/8/8/8/8/8/8 w - - 0 1"
        tensor = fen_to_tensor(fen)
        self.assertEqual(np.sum(tensor), 0.0)

    def test_single_piece(self):
        fen = "8/8/8/8/8/8/8/K7 w - - 0 1"
        tensor = fen_to_tensor(fen)
        tensor_3d = tensor.reshape(12, 8, 8)
        self.assertEqual(tensor_3d[5, 7, 0], 1.0)

    def test_one_hot_encoding(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = fen_to_tensor(fen)
        tensor_3d = tensor.reshape(12, 8, 8)
        for i in range(8):
            for j in range(8):
                planes_sum = sum(tensor_3d[p, i, j] for p in range(12))
                self.assertIn(planes_sum, [0.0, 1.0])

    def test_white_pawn_plane(self):
        fen = "8/8/8/8/8/8/PPPPPPPP/8 w - - 0 1"
        tensor = fen_to_tensor(fen)
        tensor_3d = tensor.reshape(12, 8, 8)
        pawn_plane = tensor_3d[0]
        self.assertEqual(np.sum(pawn_plane), 8.0)


class TestFenToSimpleTensor(unittest.TestCase):

    def test_shape(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = fen_to_simple_tensor(fen)
        self.assertEqual(tensor.shape, (64,))

    def test_dtype(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = fen_to_simple_tensor(fen)
        self.assertEqual(tensor.dtype, np.float32)

    def test_empty_board(self):
        fen = "8/8/8/8/8/8/8/8 w - - 0 1"
        tensor = fen_to_simple_tensor(fen)
        self.assertEqual(np.sum(tensor), 0.0)

    def test_piece_values(self):
        fen = "8/8/8/8/8/8/8/K7 w - - 0 1"
        tensor = fen_to_simple_tensor(fen)
        board = tensor.reshape(8, 8)
        self.assertEqual(board[7, 0], PIECE_TO_INT['K'])


class TestPieceMapping(unittest.TestCase):

    def test_white_pieces_positive(self):
        for piece in ['P', 'N', 'B', 'R', 'Q', 'K']:
            self.assertGreater(PIECE_TO_INT[piece], 0)

    def test_black_pieces_negative(self):
        for piece in ['p', 'n', 'b', 'r', 'q', 'k']:
            self.assertLess(PIECE_TO_INT[piece], 0)

    def test_piece_count(self):
        self.assertEqual(len(PIECE_TO_INT), 12)


if __name__ == '__main__':
    unittest.main()
