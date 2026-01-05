#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Linear, Sequential


class TestModule(unittest.TestCase):

    def test_default_train_mode(self):
        layer = Linear(3, 2)
        self.assertTrue(layer.training)

    def test_eval_mode(self):
        layer = Linear(3, 2)
        layer.eval()
        self.assertFalse(layer.training)

    def test_train_mode(self):
        layer = Linear(3, 2)
        layer.eval()
        layer.train()
        self.assertTrue(layer.training)

    def test_parameters_iterator(self):
        layer = Linear(3, 2)
        params = list(layer.parameters())
        self.assertEqual(len(params), 2)

    def test_parameters_contain_weight(self):
        layer = Linear(3, 2)
        params = list(layer.parameters())
        self.assertTrue(any(p.data.shape == (2, 3) for p in params))

    def test_parameters_contain_bias(self):
        layer = Linear(3, 2)
        params = list(layer.parameters())
        self.assertTrue(any(p.data.shape == (2,) for p in params))

    def test_zero_grad(self):
        layer = Linear(3, 2)
        layer._parameters['weight'].grad = np.ones((3, 2))
        layer._parameters['bias'].grad = np.ones((2,))
        layer.zero_grad()
        self.assertIsNone(layer._parameters['weight'].grad)
        self.assertIsNone(layer._parameters['bias'].grad)

    def test_call_method(self):
        layer = Linear(3, 2)
        x = Tensor(np.ones((1, 3)))
        y = layer(x)
        self.assertEqual(y.data.shape, (1, 2))

    def test_nested_train_mode(self):
        seq = Sequential(Linear(3, 4), Linear(4, 2))
        seq.eval()
        for module in seq._modules.values():
            self.assertFalse(module.training)
        seq.train()
        for module in seq._modules.values():
            self.assertTrue(module.training)


if __name__ == '__main__':
    unittest.main()
