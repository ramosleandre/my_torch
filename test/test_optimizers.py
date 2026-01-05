#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Linear, ReLU, MSELoss
from my_torch.optim import SGD, Adam


class TestSGD(unittest.TestCase):

    def test_basic_step(self):
        layer = Linear(3, 2)
        initial_weight = layer._parameters['weight'].data.copy()
        optimizer = SGD([layer._parameters['weight']], lr=0.1)

        layer._parameters['weight'].grad = np.ones_like(initial_weight)
        optimizer.step()

        expected = initial_weight - 0.1 * np.ones_like(initial_weight)
        np.testing.assert_allclose(layer._parameters['weight'].data, expected)

    def test_momentum(self):
        layer = Linear(2, 2)
        optimizer = SGD([layer._parameters['weight']], lr=0.1, momentum=0.9)

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)
        optimizer.step()

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)
        optimizer.step()

        self.assertTrue(np.any(optimizer.velocities[0] != 0))

    def test_weight_decay(self):
        layer = Linear(2, 2)
        initial_weight = layer._parameters['weight'].data.copy()
        optimizer = SGD([layer._parameters['weight']], lr=0.1, weight_decay=0.01)

        layer._parameters['weight'].grad = np.zeros_like(initial_weight)
        optimizer.step()

        self.assertTrue(np.linalg.norm(layer._parameters['weight'].data) < np.linalg.norm(initial_weight))

    def test_zero_grad(self):
        layer = Linear(2, 2)
        optimizer = SGD([layer._parameters['weight'], layer._parameters['bias']], lr=0.1)

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)
        layer._parameters['bias'].grad = np.ones_like(layer._parameters['bias'].data)

        optimizer.zero_grad()

        self.assertIsNone(layer._parameters['weight'].grad)
        self.assertIsNone(layer._parameters['bias'].grad)


class TestAdam(unittest.TestCase):

    def test_basic_step(self):
        layer = Linear(3, 2)
        initial_weight = layer._parameters['weight'].data.copy()
        optimizer = Adam([layer._parameters['weight']], lr=0.001)

        layer._parameters['weight'].grad = np.ones_like(initial_weight)
        optimizer.step()

        self.assertFalse(np.allclose(layer._parameters['weight'].data, initial_weight))

    def test_moment_updates(self):
        layer = Linear(2, 2)
        optimizer = Adam([layer._parameters['weight']], lr=0.001)

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)
        optimizer.step()

        self.assertTrue(np.any(optimizer.m[0] != 0))
        self.assertTrue(np.any(optimizer.v[0] != 0))

    def test_weight_decay(self):
        layer = Linear(2, 2)
        initial_weight = layer._parameters['weight'].data.copy()
        optimizer = Adam([layer._parameters['weight']], lr=0.001, weight_decay=0.01)

        layer._parameters['weight'].grad = np.zeros_like(initial_weight)
        optimizer.step()

        self.assertTrue(np.linalg.norm(layer._parameters['weight'].data) < np.linalg.norm(initial_weight))

    def test_step_counter(self):
        layer = Linear(2, 2)
        optimizer = Adam([layer._parameters['weight']], lr=0.001)

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)

        optimizer.step()
        self.assertEqual(optimizer.t, 1)

        optimizer.step()
        self.assertEqual(optimizer.t, 2)

    def test_zero_grad(self):
        layer = Linear(2, 2)
        optimizer = Adam([layer._parameters['weight'], layer._parameters['bias']], lr=0.001)

        layer._parameters['weight'].grad = np.ones_like(layer._parameters['weight'].data)
        layer._parameters['bias'].grad = np.ones_like(layer._parameters['bias'].data)

        optimizer.zero_grad()

        self.assertIsNone(layer._parameters['weight'].grad)
        self.assertIsNone(layer._parameters['bias'].grad)


class TestTrainingLoop(unittest.TestCase):

    def test_sgd_training_reduces_loss(self):
        np.random.seed(42)
        layer = Linear(3, 2)
        loss_fn = MSELoss()
        optimizer = SGD([layer._parameters['weight'], layer._parameters['bias']], lr=0.01)

        X = Tensor(np.random.randn(4, 3))
        y_true = Tensor(np.random.randn(4, 2))

        pred = layer.forward(X)
        initial_loss = loss_fn.forward(pred, y_true).data

        for _ in range(10):
            pred = layer.forward(X)
            loss = loss_fn.forward(pred, y_true)
            grad = loss_fn.backward()
            layer.backward(grad)
            optimizer.step()
            optimizer.zero_grad()

        pred = layer.forward(X)
        final_loss = loss_fn.forward(pred, y_true).data

        self.assertTrue(final_loss < initial_loss)

    def test_adam_training_reduces_loss(self):
        np.random.seed(42)
        layer = Linear(3, 2)
        loss_fn = MSELoss()
        optimizer = Adam([layer._parameters['weight'], layer._parameters['bias']], lr=0.01)

        X = Tensor(np.random.randn(4, 3))
        y_true = Tensor(np.random.randn(4, 2))

        pred = layer.forward(X)
        initial_loss = loss_fn.forward(pred, y_true).data

        for _ in range(10):
            pred = layer.forward(X)
            loss = loss_fn.forward(pred, y_true)
            grad = loss_fn.backward()
            layer.backward(grad)
            optimizer.step()
            optimizer.zero_grad()

        pred = layer.forward(X)
        final_loss = loss_fn.forward(pred, y_true).data

        self.assertTrue(final_loss < initial_loss)


if __name__ == '__main__':
    unittest.main()
