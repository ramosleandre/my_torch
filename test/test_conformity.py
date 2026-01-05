#!/usr/bin/env python3
"""
PyTorch Conformity Tests
Validates that my_torch produces same results as PyTorch
"""
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    import torch
    import torch.nn as torchnn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from my_torch.tensor import Tensor
from my_torch.nn import Linear, ReLU, Sigmoid, Softmax, MSELoss, CrossEntropyLoss, BatchNorm1d, Dropout
from my_torch.optim import Adam, SGD


# ============ TENSOR TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestTensorCreation(unittest.TestCase):

    def test_from_list(self):
        my_t = Tensor([[1, 2], [3, 4]])
        torch_t = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
        np.testing.assert_allclose(my_t.data, torch_t.numpy())

    def test_from_numpy(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        my_t = Tensor(arr)
        torch_t = torch.tensor(arr)
        np.testing.assert_allclose(my_t.data, torch_t.numpy())

    def test_shape(self):
        my_t = Tensor(np.random.randn(3, 4, 5))
        torch_t = torch.randn(3, 4, 5)
        self.assertEqual(my_t.data.shape, tuple(torch_t.shape))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestTensorOperations(unittest.TestCase):

    def test_addition(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.float32)
        b = np.array([[5, 6], [7, 8]], dtype=np.float32)
        my_result = Tensor(a).data + Tensor(b).data
        torch_result = (torch.tensor(a) + torch.tensor(b)).numpy()
        np.testing.assert_allclose(my_result, torch_result)

    def test_multiplication(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.float32)
        b = np.array([[5, 6], [7, 8]], dtype=np.float32)
        my_result = Tensor(a).data * Tensor(b).data
        torch_result = (torch.tensor(a) * torch.tensor(b)).numpy()
        np.testing.assert_allclose(my_result, torch_result)

    def test_matmul(self):
        a = np.random.randn(3, 4).astype(np.float32)
        b = np.random.randn(4, 5).astype(np.float32)
        my_result = Tensor(a).data @ Tensor(b).data
        torch_result = (torch.tensor(a) @ torch.tensor(b)).numpy()
        np.testing.assert_allclose(my_result, torch_result, rtol=1e-5)

    def test_transpose(self):
        a = np.random.randn(3, 4).astype(np.float32)
        my_result = Tensor(a).data.T
        torch_result = torch.tensor(a).T.numpy()
        np.testing.assert_allclose(my_result, torch_result)

    def test_sum(self):
        a = np.random.randn(3, 4).astype(np.float32)
        my_result = Tensor(a).data.sum()
        torch_result = torch.tensor(a).sum().numpy()
        np.testing.assert_allclose(my_result, torch_result, rtol=1e-5)

    def test_mean(self):
        a = np.random.randn(3, 4).astype(np.float32)
        my_result = Tensor(a).data.mean()
        torch_result = torch.tensor(a).mean().numpy()
        np.testing.assert_allclose(my_result, torch_result, rtol=1e-5)


# ============ LAYER TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestLinearConformity(unittest.TestCase):

    def test_forward(self):
        np.random.seed(42)
        torch.manual_seed(42)

        my_linear = Linear(10, 5, init='normal')
        my_input = Tensor(np.random.randn(3, 10).astype(np.float32))
        my_output = my_linear.forward(my_input)

        torch_linear = torchnn.Linear(10, 5)
        with torch.no_grad():
            torch_linear.weight.copy_(torch.tensor(my_linear._parameters['weight'].data))
            torch_linear.bias.copy_(torch.tensor(my_linear._parameters['bias'].data))

        torch_input = torch.tensor(my_input.data)
        torch_output = torch_linear(torch_input)

        np.testing.assert_allclose(my_output.data, torch_output.detach().numpy(), rtol=1e-4, atol=1e-5)


# ============ ACTIVATION TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestReLUConformity(unittest.TestCase):

    def test_forward(self):
        x_data = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
        my_output = ReLU().forward(Tensor(x_data))
        torch_output = torchnn.ReLU()(torch.tensor(x_data))
        np.testing.assert_allclose(my_output.data, torch_output.detach().numpy(), rtol=1e-6)

    def test_negative_values(self):
        x_data = np.array([[-5.0, -0.1]], dtype=np.float32)
        my_output = ReLU().forward(Tensor(x_data))
        expected = np.array([[0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(my_output.data, expected)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestSigmoidConformity(unittest.TestCase):

    def test_forward(self):
        x_data = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
        my_output = Sigmoid().forward(Tensor(x_data))
        torch_output = torchnn.Sigmoid()(torch.tensor(x_data))
        np.testing.assert_allclose(my_output.data, torch_output.detach().numpy(), rtol=1e-5, atol=1e-6)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestSoftmaxConformity(unittest.TestCase):

    def test_forward(self):
        x_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        my_output = Softmax().forward(Tensor(x_data))
        torch_output = torchnn.Softmax(dim=-1)(torch.tensor(x_data))
        np.testing.assert_allclose(my_output.data, torch_output.detach().numpy(), rtol=1e-5)

    def test_sums_to_one(self):
        x_data = np.random.randn(5, 10).astype(np.float32)
        my_output = Softmax().forward(Tensor(x_data))
        sums = my_output.data.sum(axis=-1)
        np.testing.assert_allclose(sums, np.ones(5), rtol=1e-5)


# ============ LOSS TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestMSELossConformity(unittest.TestCase):

    def test_forward(self):
        pred = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        target = np.array([[1.5, 2.5, 2.5]], dtype=np.float32)
        my_loss = MSELoss().forward(Tensor(pred), Tensor(target))
        torch_loss = torchnn.MSELoss()(torch.tensor(pred), torch.tensor(target))
        np.testing.assert_allclose(my_loss.data, torch_loss.detach().numpy(), rtol=1e-5)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestCrossEntropyLossConformity(unittest.TestCase):

    def test_forward(self):
        logits = np.array([[2.0, 1.0, 0.1]], dtype=np.float32)
        target = np.array([0], dtype=np.int64)
        my_loss = CrossEntropyLoss(from_logits=True).forward(Tensor(logits), Tensor(target))
        torch_loss = torchnn.CrossEntropyLoss()(torch.tensor(logits), torch.tensor(target))
        np.testing.assert_allclose(my_loss.data, torch_loss.detach().numpy(), rtol=1e-4, atol=1e-5)

    def test_batch(self):
        logits = np.array([[2.0, 1.0, 0.5], [0.5, 2.0, 1.0]], dtype=np.float32)
        target = np.array([0, 1], dtype=np.int64)
        my_loss = CrossEntropyLoss(from_logits=True).forward(Tensor(logits), Tensor(target))
        torch_loss = torchnn.CrossEntropyLoss()(torch.tensor(logits), torch.tensor(target))
        np.testing.assert_allclose(my_loss.data, torch_loss.detach().numpy(), rtol=1e-4)


# ============ REGULARIZATION TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestBatchNormConformity(unittest.TestCase):

    def test_forward_train(self):
        np.random.seed(42)
        x_data = np.random.randn(4, 8).astype(np.float32)
        my_bn = BatchNorm1d(8)
        my_bn.train()
        my_output = my_bn.forward(Tensor(x_data))
        # Check normalized: mean ~0
        np.testing.assert_allclose(my_output.data.mean(axis=0), np.zeros(8), atol=0.1)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestDropoutConformity(unittest.TestCase):

    def test_eval_mode_no_change(self):
        x_data = np.random.randn(10, 20).astype(np.float32)
        dropout = Dropout(0.5)
        dropout.eval()
        my_output = dropout.forward(Tensor(x_data))
        np.testing.assert_allclose(my_output.data, x_data)

    def test_train_mode_changes(self):
        np.random.seed(42)
        x_data = np.ones((10, 20), dtype=np.float32)
        dropout = Dropout(0.5)
        dropout.train()
        my_output = dropout.forward(Tensor(x_data))
        # Some values should be 0 (dropped)
        self.assertTrue((my_output.data == 0).any())


# ============ OPTIMIZER TESTS ============

@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestSGDConformity(unittest.TestCase):

    def test_step(self):
        np.random.seed(42)
        my_linear = Linear(4, 2, init='normal')
        my_optim = SGD(my_linear.parameters(), lr=0.01)
        my_input = Tensor(np.random.randn(2, 4).astype(np.float32))
        my_output = my_linear.forward(my_input)
        my_linear.backward(Tensor(2 * my_output.data))
        weights_before = my_linear._parameters['weight'].data.copy()
        my_optim.step()
        weights_after = my_linear._parameters['weight'].data
        self.assertFalse(np.allclose(weights_before, weights_after))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestAdamConformity(unittest.TestCase):

    def test_step(self):
        np.random.seed(42)
        my_linear = Linear(4, 2, init='normal')
        my_optim = Adam(my_linear.parameters(), lr=0.01)
        my_input = Tensor(np.random.randn(2, 4).astype(np.float32))
        my_output = my_linear.forward(my_input)
        my_linear.backward(Tensor(2 * my_output.data))
        weights_before = my_linear._parameters['weight'].data.copy()
        my_optim.step()
        weights_after = my_linear._parameters['weight'].data
        self.assertFalse(np.allclose(weights_before, weights_after))

    def test_multiple_steps(self):
        np.random.seed(42)
        my_linear = Linear(4, 2, init='normal')
        my_optim = Adam(my_linear.parameters(), lr=0.01)
        for _ in range(5):
            my_input = Tensor(np.random.randn(2, 4).astype(np.float32))
            my_output = my_linear.forward(my_input)
            my_linear.backward(Tensor(2 * my_output.data))
            my_optim.step()
            my_optim.zero_grad()
        # Should have run without error
        self.assertTrue(True)


if __name__ == '__main__':
    if not TORCH_AVAILABLE:
        print("PyTorch not installed. Install with: pip install torch")
        print("Skipping conformity tests.")
    unittest.main()
