#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import ReLU, LeakyReLU, Sigmoid, Softmax


class TestReLU(unittest.TestCase):

    def setUp(self):
        self.relu = ReLU()

    def test_forward_positive(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        y = self.relu.forward(x)
        np.testing.assert_array_equal(y.data, [[1.0, 2.0, 3.0]])

    def test_forward_negative(self):
        x = Tensor(np.array([[-1.0, -2.0, -3.0]]), requires_grad=True)
        y = self.relu.forward(x)
        np.testing.assert_array_equal(y.data, [[0.0, 0.0, 0.0]])

    def test_forward_zero(self):
        x = Tensor(np.array([[0.0]]), requires_grad=True)
        y = self.relu.forward(x)
        np.testing.assert_array_equal(y.data, [[0.0]])

    def test_forward_mixed(self):
        x = Tensor(np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]]), requires_grad=True)
        y = self.relu.forward(x)
        expected = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]])
        np.testing.assert_array_equal(y.data, expected)

    def test_backward(self):
        x = Tensor(np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]]), requires_grad=True)
        self.relu.forward(x)
        grad = Tensor(np.ones((1, 5)))
        grad_input = self.relu.backward(grad)
        expected = np.array([[0.0, 0.0, 0.0, 1.0, 1.0]])
        np.testing.assert_array_equal(grad_input.data, expected)

    def test_backward_scaled_gradient(self):
        x = Tensor(np.array([[-1.0, 1.0]]), requires_grad=True)
        self.relu.forward(x)
        grad = Tensor(np.array([[2.0, 3.0]]))
        grad_input = self.relu.backward(grad)
        expected = np.array([[0.0, 3.0]])
        np.testing.assert_array_equal(grad_input.data, expected)


class TestLeakyReLU(unittest.TestCase):

    def setUp(self):
        self.leaky_relu = LeakyReLU(negative_slope=0.1)

    def test_forward_positive(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        y = self.leaky_relu.forward(x)
        np.testing.assert_array_equal(y.data, [[1.0, 2.0, 3.0]])

    def test_forward_negative(self):
        x = Tensor(np.array([[-1.0, -2.0]]), requires_grad=True)
        y = self.leaky_relu.forward(x)
        expected = np.array([[-0.1, -0.2]])
        np.testing.assert_allclose(y.data, expected)

    def test_forward_mixed(self):
        x = Tensor(np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]]), requires_grad=True)
        y = self.leaky_relu.forward(x)
        expected = np.array([[-0.2, -0.1, 0.0, 1.0, 2.0]])
        np.testing.assert_allclose(y.data, expected)

    def test_backward(self):
        x = Tensor(np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]]), requires_grad=True)
        self.leaky_relu.forward(x)
        grad = Tensor(np.ones((1, 5)))
        grad_input = self.leaky_relu.backward(grad)
        expected = np.array([[0.1, 0.1, 0.1, 1.0, 1.0]])
        np.testing.assert_allclose(grad_input.data, expected)

    def test_custom_slope(self):
        leaky = LeakyReLU(negative_slope=0.2)
        x = Tensor(np.array([[-1.0]]), requires_grad=True)
        y = leaky.forward(x)
        np.testing.assert_allclose(y.data, [[-0.2]])


class TestSigmoid(unittest.TestCase):

    def setUp(self):
        self.sigmoid = Sigmoid()

    def test_forward_zero(self):
        x = Tensor(np.array([[0.0]]), requires_grad=True)
        y = self.sigmoid.forward(x)
        np.testing.assert_allclose(y.data, [[0.5]], rtol=1e-6)

    def test_forward_positive(self):
        x = Tensor(np.array([[1.0]]), requires_grad=True)
        y = self.sigmoid.forward(x)
        expected = 1.0 / (1.0 + np.exp(-1.0))
        np.testing.assert_allclose(y.data, [[expected]], rtol=1e-6)

    def test_forward_negative(self):
        x = Tensor(np.array([[-1.0]]), requires_grad=True)
        y = self.sigmoid.forward(x)
        expected = 1.0 / (1.0 + np.exp(1.0))
        np.testing.assert_allclose(y.data, [[expected]], rtol=1e-6)

    def test_forward_range(self):
        x = Tensor(np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]]), requires_grad=True)
        y = self.sigmoid.forward(x)
        self.assertTrue(np.all(y.data >= 0))
        self.assertTrue(np.all(y.data <= 1))

    def test_backward(self):
        x = Tensor(np.array([[0.0]]), requires_grad=True)
        y = self.sigmoid.forward(x)
        grad = Tensor(np.ones_like(y.data))
        grad_input = self.sigmoid.backward(grad)
        np.testing.assert_allclose(grad_input.data, [[0.25]], rtol=1e-6)

    def test_backward_gradient_propagation(self):
        x = Tensor(np.array([[0.0]]), requires_grad=True)
        self.sigmoid.forward(x)
        grad = Tensor(np.array([[2.0]]))
        grad_input = self.sigmoid.backward(grad)
        np.testing.assert_allclose(grad_input.data, [[0.5]], rtol=1e-6)


class TestSoftmax(unittest.TestCase):

    def setUp(self):
        self.softmax = Softmax(axis=-1)

    def test_forward_sum_to_one(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        y = self.softmax.forward(x)
        sums = np.sum(y.data, axis=-1)
        np.testing.assert_allclose(sums, [1.0], rtol=1e-6)

    def test_forward_all_equal(self):
        x = Tensor(np.array([[1.0, 1.0, 1.0]]), requires_grad=True)
        y = self.softmax.forward(x)
        expected = np.array([[1/3, 1/3, 1/3]])
        np.testing.assert_allclose(y.data, expected, rtol=1e-6)

    def test_forward_positive_values(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        y = self.softmax.forward(x)
        self.assertTrue(np.all(y.data > 0))

    def test_forward_batch(self):
        x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
        y = self.softmax.forward(x)
        sums = np.sum(y.data, axis=-1)
        np.testing.assert_allclose(sums, [1.0, 1.0], rtol=1e-6)

    def test_backward(self):
        x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
        self.softmax.forward(x)
        grad = Tensor(np.ones((1, 3)))
        grad_input = self.softmax.backward(grad)
        self.assertEqual(grad_input.data.shape, (1, 3))


if __name__ == '__main__':
    unittest.main()
