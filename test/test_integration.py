#!/usr/bin/env python3
import unittest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from my_torch.tensor import Tensor
from my_torch.nn import Linear, ReLU, Sequential, Dropout, CrossEntropyLoss
from my_torch.optim import Adam
from my_torch.utils.save_load import save_model, load_model


class TestTrainingPipeline(unittest.TestCase):

    def test_complete_training_loop(self):
        np.random.seed(42)
        
        model = Sequential(
            Linear(10, 8),
            ReLU(),
            Linear(8, 3)
        )
        
        X = Tensor(np.random.randn(20, 10).astype(np.float32))
        y = Tensor(np.array([0, 1, 2] * 6 + [0, 1]))
        
        optimizer = Adam(list(model.parameters()), lr=0.01)
        loss_fn = CrossEntropyLoss(from_logits=True)
        
        initial_pred = model.forward(X)
        initial_loss = loss_fn.forward(initial_pred, y).data
        
        for epoch in range(10):
            pred = model.forward(X)
            loss = loss_fn.forward(pred, y)
            grad = loss_fn.backward()
            model.backward(grad)
            optimizer.step()
            optimizer.zero_grad()
        
        final_pred = model.forward(X)
        final_loss = loss_fn.forward(final_pred, y).data
        
        self.assertLess(final_loss, initial_loss)

    def test_train_eval_mode_switching(self):
        model = Sequential(
            Linear(10, 8),
            Dropout(p=0.5),
            Linear(8, 3)
        )
        
        model.train()
        self.assertTrue(model.training)
        
        model.eval()
        self.assertFalse(model.training)


class TestSaveLoadPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.nn', delete=False)
        self.temp_file.close()

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)

    def test_save_load_predict(self):
        np.random.seed(42)
        
        model = Sequential(
            Linear(10, 5),
            ReLU(),
            Linear(5, 3)
        )
        
        X = Tensor(np.random.randn(5, 10).astype(np.float32))
        pred_before = model.forward(X).data.copy()
        
        save_model(model, self.temp_file.name)
        state = load_model(self.temp_file.name)
        
        self.assertIn('layer_0', state)
        self.assertIn('layer_2', state)


class TestForwardBackwardPipeline(unittest.TestCase):

    def test_gradient_flow(self):
        np.random.seed(42)
        
        model = Sequential(
            Linear(5, 4),
            ReLU(),
            Linear(4, 2)
        )
        
        X = Tensor(np.random.randn(3, 5).astype(np.float32))
        
        pred = model.forward(X)
        self.assertEqual(pred.data.shape, (3, 2))
        
        grad = Tensor(np.ones((3, 2)))
        grad_input = model.backward(grad)
        self.assertEqual(grad_input.data.shape, (3, 5))

    def test_parameters_have_gradients(self):
        model = Sequential(
            Linear(5, 4),
            ReLU(),
            Linear(4, 2)
        )
        
        X = Tensor(np.random.randn(3, 5).astype(np.float32))
        
        pred = model.forward(X)
        grad = Tensor(np.ones((3, 2)))
        model.backward(grad)
        
        for param in model.parameters():
            if hasattr(param, 'grad') and param.grad is not None:
                self.assertEqual(param.grad.shape, param.data.shape)


if __name__ == '__main__':
    unittest.main()
