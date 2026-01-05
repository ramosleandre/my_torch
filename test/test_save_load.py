#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Linear, Sequential, ReLU
from my_torch.utils.save_load import save_model, load_model


class TestSaveModel(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.nn', delete=False)
        self.temp_file.close()

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)

    def test_save_creates_file(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        self.assertTrue(os.path.exists(self.temp_file.name))

    def test_save_file_not_empty(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        self.assertGreater(os.path.getsize(self.temp_file.name), 0)


class TestLoadModel(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.nn', delete=False)
        self.temp_file.close()

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)

    def test_load_returns_dict(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        state = load_model(self.temp_file.name)
        self.assertIsInstance(state, dict)

    def test_load_contains_class_name(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        state = load_model(self.temp_file.name)
        self.assertIn('class_name', state)

    def test_load_contains_parameters(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        state = load_model(self.temp_file.name)
        self.assertIn('parameters', state)


class TestSaveLoadRoundtrip(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.nn', delete=False)
        self.temp_file.close()

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)

    def test_roundtrip_preserves_weights(self):
        layer = Linear(3, 2)
        original_weight = layer._parameters['weight'].data.copy()
        original_bias = layer._parameters['bias'].data.copy()

        save_model(layer, self.temp_file.name)
        state = load_model(self.temp_file.name)

        np.testing.assert_array_equal(state['parameters']['weight'], original_weight)
        np.testing.assert_array_equal(state['parameters']['bias'], original_bias)

    def test_roundtrip_class_name(self):
        layer = Linear(3, 2)
        save_model(layer, self.temp_file.name)
        state = load_model(self.temp_file.name)
        self.assertEqual(state['class_name'], 'Linear')

    def test_roundtrip_sequential(self):
        seq = Sequential(Linear(3, 4), ReLU(), Linear(4, 2))
        save_model(seq, self.temp_file.name)
        state = load_model(self.temp_file.name)
        self.assertEqual(state['class_name'], 'Sequential')


if __name__ == '__main__':
    unittest.main()
