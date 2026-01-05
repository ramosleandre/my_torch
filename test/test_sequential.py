#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Sequential, Linear, ReLU


class TestSequential(unittest.TestCase):

    def test_init_empty(self):
        seq = Sequential()
        self.assertEqual(len(seq.layers), 0)

    def test_init_with_layers(self):
        seq = Sequential(Linear(3, 2), ReLU())
        self.assertEqual(len(seq.layers), 2)

    def test_forward_single_layer(self):
        seq = Sequential(Linear(3, 2))
        x = Tensor(np.ones((1, 3)))
        y = seq.forward(x)
        self.assertEqual(y.data.shape, (1, 2))

    def test_forward_multiple_layers(self):
        seq = Sequential(
            Linear(3, 4),
            ReLU(),
            Linear(4, 2)
        )
        x = Tensor(np.ones((1, 3)))
        y = seq.forward(x)
        self.assertEqual(y.data.shape, (1, 2))

    def test_forward_call_syntax(self):
        seq = Sequential(Linear(3, 2), ReLU())
        x = Tensor(np.ones((1, 3)))
        y = seq(x)
        self.assertEqual(y.data.shape, (1, 2))

    def test_backward(self):
        seq = Sequential(Linear(3, 2), ReLU())
        x = Tensor(np.ones((1, 3)), requires_grad=True)
        y = seq.forward(x)
        grad = Tensor(np.ones((1, 2)))
        grad_input = seq.backward(grad)
        self.assertEqual(grad_input.data.shape, (1, 3))

    def test_add_layer(self):
        seq = Sequential(Linear(3, 4))
        self.assertEqual(len(seq.layers), 1)
        seq.add(ReLU())
        self.assertEqual(len(seq.layers), 2)
        seq.add(Linear(4, 2))
        self.assertEqual(len(seq.layers), 3)

    def test_add_then_forward(self):
        seq = Sequential()
        seq.add(Linear(3, 2))
        seq.add(ReLU())
        x = Tensor(np.ones((1, 3)))
        y = seq.forward(x)
        self.assertEqual(y.data.shape, (1, 2))

    def test_parameters(self):
        seq = Sequential(Linear(3, 4), Linear(4, 2))
        params = list(seq.parameters())
        self.assertEqual(len(params), 4)

    def test_modules_registered(self):
        seq = Sequential(Linear(3, 2), ReLU())
        self.assertEqual(len(seq._modules), 2)


if __name__ == '__main__':
    unittest.main()
