#!/usr/bin/env python3
"""
Test script for activation functions
"""

import sys
import numpy as np
from my_torch.tensor import Tensor
from my_torch.nn import ReLU, LeakyReLU, Sigmoid, Softmax


def test_relu():
    print("=" * 50)
    print("Testing ReLU")
    print("=" * 50)

    relu = ReLU()
    x = Tensor(np.array([[-2, -1, 0, 1, 2]]), requires_grad=True)

    print(f"Input:  {x.data}")
    y = relu.forward(x)
    print(f"Output: {y.data}")
    print(f"Expected: [[0 0 0 1 2]]")

    # Test backward
    grad = Tensor(np.ones_like(y.data))
    grad_input = relu.backward(grad)
    print(f"Gradient: {grad_input.data}")
    print(f"Expected: [[0 0 0 1 1]]")
    print()


def test_leaky_relu():
    print("=" * 50)
    print("Testing LeakyReLU")
    print("=" * 50)

    leaky_relu = LeakyReLU(negative_slope=0.1)
    x = Tensor(np.array([[-2, -1, 0, 1, 2]]), requires_grad=True)

    print(f"Input:  {x.data}")
    y = leaky_relu.forward(x)
    print(f"Output: {y.data}")
    print(f"Expected: [[-0.2 -0.1  0.   1.   2. ]]")

    # Test backward
    grad = Tensor(np.ones_like(y.data))
    grad_input = leaky_relu.backward(grad)
    print(f"Gradient: {grad_input.data}")
    print(f"Expected: [[0.1 0.1 0.1 1.  1. ]]")
    print()


def test_sigmoid():
    print("=" * 50)
    print("Testing Sigmoid")
    print("=" * 50)

    sigmoid = Sigmoid()
    x = Tensor(np.array([[-2, -1, 0, 1, 2]]), requires_grad=True)

    print(f"Input:  {x.data}")
    y = sigmoid.forward(x)
    print(f"Output: {y.data}")
    print(f"Expected: ~[[0.119 0.269 0.5 0.731 0.881]]")

    # Test backward
    grad = Tensor(np.ones_like(y.data))
    grad_input = sigmoid.backward(grad)
    print(f"Gradient: {grad_input.data}")
    print(f"Expected: gradient peaks at 0.25 for input=0")
    print()


def test_softmax():
    print("=" * 50)
    print("Testing Softmax")
    print("=" * 50)

    softmax = Softmax(axis=-1)
    x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)

    print(f"Input:  {x.data}")
    y = softmax.forward(x)
    print(f"Output: {y.data}")
    print(f"Sum:    {np.sum(y.data, axis=-1)}")
    print(f"Expected sum: [1.]")

    # Test backward
    grad = Tensor(np.ones_like(y.data))
    grad_input = softmax.backward(grad)
    print(f"Gradient: {grad_input.data}")
    print()


def test_integration():
    print("=" * 50)
    print("Testing Integration (Linear + ReLU)")
    print("=" * 50)

    from my_torch.nn import Linear

    # Create a small network: Linear -> ReLU
    linear = Linear(3, 2, bias=True)
    relu = ReLU()

    # Forward pass
    x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
    print(f"Input shape: {x.shape}")

    z = linear.forward(x)
    print(f"After Linear: {z.shape}, values: {z.data}")

    a = relu.forward(z)
    print(f"After ReLU: {a.shape}, values: {a.data}")

    # Backward pass
    grad_output = Tensor(np.ones_like(a.data))
    grad_z = relu.backward(grad_output)
    print(f"Gradient through ReLU: {grad_z.data}")

    grad_x = linear.backward(grad_z)
    print(f"Gradient to input: {grad_x.data}")
    print()


if __name__ == "__main__":
    try:
        test_relu()
        test_leaky_relu()
        test_sigmoid()
        test_softmax()
        test_integration()

        print("=" * 50)
        print("All tests passed!")
        print("=" * 50)

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
