#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import MSELoss, CrossEntropyLoss


class TestMSELoss(unittest.TestCase):

    def setUp(self):
        self.mse = MSELoss()

    def test_forward_identical(self):
        pred = Tensor(np.array([[1.0, 2.0, 3.0]]))
        target = Tensor(np.array([[1.0, 2.0, 3.0]]))
        loss = self.mse.forward(pred, target)
        np.testing.assert_allclose(loss.data, 0.0, atol=1e-7)

    def test_forward_simple(self):
        pred = Tensor(np.array([[1.0, 2.0, 3.0]]))
        target = Tensor(np.array([[1.5, 2.5, 2.5]]))
        loss = self.mse.forward(pred, target)
        expected = np.mean([0.25, 0.25, 0.25])
        np.testing.assert_allclose(loss.data, expected, rtol=1e-5)

    def test_forward_single_value(self):
        pred = Tensor(np.array([[2.0]]))
        target = Tensor(np.array([[0.0]]))
        loss = self.mse.forward(pred, target)
        np.testing.assert_allclose(loss.data, 4.0, rtol=1e-5)

    def test_forward_batch(self):
        pred = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
        target = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
        loss = self.mse.forward(pred, target)
        np.testing.assert_allclose(loss.data, 0.0, atol=1e-7)

    def test_backward(self):
        pred = Tensor(np.array([[1.0, 2.0, 3.0]]))
        target = Tensor(np.array([[1.5, 2.5, 2.5]]))
        self.mse.forward(pred, target)
        grad = self.mse.backward()
        self.assertEqual(grad.data.shape, pred.data.shape)

    def test_backward_direction(self):
        pred = Tensor(np.array([[2.0]]))
        target = Tensor(np.array([[1.0]]))
        self.mse.forward(pred, target)
        grad = self.mse.backward()
        self.assertTrue(grad.data[0, 0] > 0)


class TestCrossEntropyLoss(unittest.TestCase):

    def setUp(self):
        self.ce = CrossEntropyLoss(from_logits=True)

    def test_forward_basic(self):
        logits = Tensor(np.array([[2.0, 1.0, 0.1]]))
        target = Tensor(np.array([0]))
        loss = self.ce.forward(logits, target)
        self.assertTrue(loss.data > 0)

    def test_forward_correct_class(self):
        logits = Tensor(np.array([[10.0, 0.0, 0.0]]))
        target = Tensor(np.array([0]))
        loss = self.ce.forward(logits, target)
        self.assertTrue(loss.data < 0.1)

    def test_forward_wrong_class(self):
        logits = Tensor(np.array([[0.0, 0.0, 10.0]]))
        target = Tensor(np.array([0]))
        loss = self.ce.forward(logits, target)
        self.assertTrue(loss.data > 5.0)

    def test_forward_batch(self):
        logits = Tensor(np.array([[2.0, 1.0], [1.0, 2.0]]))
        target = Tensor(np.array([0, 1]))
        loss = self.ce.forward(logits, target)
        self.assertTrue(loss.data > 0)

    def test_backward_shape(self):
        logits = Tensor(np.array([[2.0, 1.0, 0.1]]))
        target = Tensor(np.array([0]))
        self.ce.forward(logits, target)
        grad = self.ce.backward()
        self.assertEqual(grad.data.shape, logits.data.shape)

    def test_backward_direction(self):
        logits = Tensor(np.array([[2.0, 1.0, 0.0]]))
        target = Tensor(np.array([0]))
        self.ce.forward(logits, target)
        grad = self.ce.backward()
        self.assertTrue(grad.data[0, 0] < grad.data[0, 1])


if __name__ == '__main__':
    unittest.main()
