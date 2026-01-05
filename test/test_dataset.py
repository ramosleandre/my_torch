#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.utils.dataset import load_dataset, parse_label, LABEL_MAP


class TestParseLabel(unittest.TestCase):

    def test_nothing_label(self):
        self.assertEqual(parse_label('Nothing'), 0)

    def test_check_white_label(self):
        self.assertEqual(parse_label('Check White'), 1)

    def test_check_black_label(self):
        self.assertEqual(parse_label('Check Black'), 2)

    def test_checkmate_white_label(self):
        self.assertEqual(parse_label('Checkmate White'), 3)

    def test_checkmate_black_label(self):
        self.assertEqual(parse_label('Checkmate Black'), 4)

    def test_case_insensitive(self):
        self.assertEqual(parse_label('nothing'), 0)
        self.assertEqual(parse_label('NOTHING'), 0)

    def test_unknown_defaults_to_nothing(self):
        self.assertEqual(parse_label('Unknown'), 0)


class TestLabelMap(unittest.TestCase):

    def test_label_map_contains_nothing(self):
        self.assertIn('Nothing', LABEL_MAP)

    def test_label_map_contains_check_white(self):
        self.assertIn('Check White', LABEL_MAP)

    def test_label_map_contains_checkmate_white(self):
        self.assertIn('Checkmate White', LABEL_MAP)

    def test_label_values_range(self):
        for value in LABEL_MAP.values():
            self.assertIn(value, [0, 1, 2, 3, 4])


class TestLoadDataset(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
        self.temp_file.write("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing\n")
        self.temp_file.write("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 Check White\n")
        self.temp_file.write("8/8/8/8/8/8/8/4K2k w - - 0 1 Checkmate White\n")
        self.temp_file.close()

    def tearDown(self):
        os.unlink(self.temp_file.name)

    def test_load_dataset_shapes(self):
        X, y = load_dataset(self.temp_file.name)
        self.assertEqual(X.shape[0], 3)
        self.assertEqual(X.shape[1], 768)
        self.assertEqual(y.shape[0], 3)

    def test_load_dataset_dtypes(self):
        X, y = load_dataset(self.temp_file.name)
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.int32)

    def test_load_dataset_labels(self):
        X, y = load_dataset(self.temp_file.name)
        self.assertEqual(y[0], 0)  # Nothing
        self.assertEqual(y[1], 1)  # Check White
        self.assertEqual(y[2], 3)  # Checkmate White

    def test_load_dataset_simple_mode(self):
        X, y = load_dataset(self.temp_file.name, simple=True)
        self.assertEqual(X.shape[1], 64)


if __name__ == '__main__':
    unittest.main()
