#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import BatchNorm1d


class TestBatchNorm1d(unittest.TestCase):

    def test_init(self):
        bn = BatchNorm1d(10)
        self.assertEqual(bn.num_features, 10)

    def test_forward_shape(self):
        bn = BatchNorm1d(5)
        x = Tensor(np.random.randn(4, 5).astype(np.float32))
        y = bn.forward(x)
        self.assertEqual(y.data.shape, (4, 5))

    def test_forward_normalized(self):
        bn = BatchNorm1d(5)
        bn.train()
        x = Tensor(np.random.randn(100, 5).astype(np.float32) * 10 + 5)
        y = bn.forward(x)
        # Output should be roughly normalized
        self.assertAlmostEqual(np.mean(y.data), 0, delta=0.5)
        self.assertAlmostEqual(np.std(y.data), 1, delta=0.5)

    def test_eval_mode_uses_running_stats(self):
        bn = BatchNorm1d(5)
        bn.train()
        # Train with some data
        for _ in range(10):
            x = Tensor(np.random.randn(32, 5).astype(np.float32) * 5 + 10)
            bn.forward(x)
        
        # Running stats should be updated
        self.assertFalse(np.allclose(bn.running_mean, 0))
        
        bn.eval()
        x_test = Tensor(np.random.randn(4, 5).astype(np.float32))
        y = bn.forward(x_test)
        self.assertEqual(y.data.shape, (4, 5))

    def test_backward_shape(self):
        bn = BatchNorm1d(5)
        bn.train()
        x = Tensor(np.random.randn(4, 5).astype(np.float32), requires_grad=True)
        y = bn.forward(x)
        grad = Tensor(np.ones((4, 5)))
        grad_input = bn.backward(grad)
        self.assertEqual(grad_input.data.shape, (4, 5))

    def test_parameters_have_gradients(self):
        bn = BatchNorm1d(5)
        bn.train()
        x = Tensor(np.random.randn(4, 5).astype(np.float32), requires_grad=True)
        bn.forward(x)
        grad = Tensor(np.ones((4, 5)))
        bn.backward(grad)
        
        self.assertIsNotNone(bn._parameters['gamma'].grad)
        self.assertIsNotNone(bn._parameters['beta'].grad)


if __name__ == '__main__':
    unittest.main()
