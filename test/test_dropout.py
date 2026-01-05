#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Dropout


class TestDropout(unittest.TestCase):

    def test_init_default(self):
        dropout = Dropout()
        self.assertEqual(dropout.p, 0.5)

    def test_init_custom_rate(self):
        dropout = Dropout(p=0.3)
        self.assertEqual(dropout.p, 0.3)

    def test_eval_mode_passthrough(self):
        dropout = Dropout(p=0.5)
        dropout.eval()
        x = Tensor(np.ones((1, 10)))
        y = dropout.forward(x)
        np.testing.assert_array_equal(y.data, x.data)

    def test_train_mode_applies_dropout(self):
        np.random.seed(42)
        dropout = Dropout(p=0.5)
        dropout.train()
        x = Tensor(np.ones((1, 100)))
        y = dropout.forward(x)
        self.assertTrue(np.any(y.data == 0))

    def test_train_mode_scaling(self):
        np.random.seed(42)
        dropout = Dropout(p=0.5)
        dropout.train()
        x = Tensor(np.ones((1, 1000)))
        y = dropout.forward(x)
        active_values = y.data[y.data > 0]
        expected_scale = 1.0 / (1.0 - 0.5)
        np.testing.assert_allclose(active_values, expected_scale, rtol=1e-6)

    def test_backward_eval_mode(self):
        dropout = Dropout(p=0.5)
        dropout.eval()
        x = Tensor(np.ones((1, 10)))
        dropout.forward(x)
        grad = Tensor(np.ones((1, 10)))
        grad_input = dropout.backward(grad)
        np.testing.assert_array_equal(grad_input.data, grad.data)

    def test_backward_train_mode(self):
        np.random.seed(42)
        dropout = Dropout(p=0.5)
        dropout.train()
        x = Tensor(np.ones((1, 10)))
        y = dropout.forward(x)
        grad = Tensor(np.ones((1, 10)))
        grad_input = dropout.backward(grad)
        self.assertEqual(grad_input.data.shape, x.data.shape)

    def test_backward_mask_consistency(self):
        np.random.seed(42)
        dropout = Dropout(p=0.5)
        dropout.train()
        x = Tensor(np.ones((1, 10)))
        y = dropout.forward(x)
        grad = Tensor(np.ones((1, 10)))
        grad_input = dropout.backward(grad)
        zero_positions_forward = (y.data == 0)
        zero_positions_backward = (grad_input.data == 0)
        np.testing.assert_array_equal(zero_positions_forward, zero_positions_backward)


if __name__ == '__main__':
    unittest.main()
