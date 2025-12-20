# -*- coding: utf-8 -*-
"""
Chess Network Architectures
"""

from ..nn import Module, Linear, ReLU, Dropout, Softmax


class ChessNetSimple(Module):
    """
    Simple chess network - Check/Nothing (2 classes)
    """

    def __init__(self, input_size=768):
        super().__init__()
        # Use He initialization for ReLU layers
        self.fc1 = Linear(input_size, 256, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.3)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(256, 128, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        # Xavier for output layer (no ReLU after)
        self.fc3 = Linear(128, 2, init='xavier')
        self._modules['fc3'] = self.fc3

        self.softmax = Softmax()
        self._modules['softmax'] = self.softmax

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.softmax(x)
        return x

    def backward(self, grad_output):
        grad = self.softmax.backward(grad_output)
        grad = self.fc3.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.dropout1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad


class ChessNetMedium(Module):
    """
    Medium chess network - Checkmate/Check/Nothing (3 classes)
    """

    def __init__(self, input_size=768):
        super().__init__()
        # Use He initialization for ReLU layers
        self.fc1 = Linear(input_size, 512, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.3)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(512, 256, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        self.dropout2 = Dropout(0.3)
        self._modules['dropout2'] = self.dropout2

        self.fc3 = Linear(256, 128, init='he')
        self._modules['fc3'] = self.fc3

        self.relu3 = ReLU()
        self._modules['relu3'] = self.relu3

        # Xavier for output layer
        self.fc4 = Linear(128, 3, init='xavier')
        self._modules['fc4'] = self.fc4

        self.softmax = Softmax()
        self._modules['softmax'] = self.softmax

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.fc4(x)
        x = self.softmax(x)
        return x

    def backward(self, grad_output):
        grad = self.softmax.backward(grad_output)
        grad = self.fc4.backward(grad)
        grad = self.relu3.backward(grad)
        grad = self.fc3.backward(grad)
        grad = self.dropout2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.dropout1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad


class ChessNetFull(Module):
    """
    Full chess network - 5 classes (Checkmate White/Black, Check White/Black, Nothing)
    """

    def __init__(self, input_size=768):
        super().__init__()
        # Use He initialization for ReLU layers
        self.fc1 = Linear(input_size, 1024, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.4)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(1024, 512, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        self.dropout2 = Dropout(0.4)
        self._modules['dropout2'] = self.dropout2

        self.fc3 = Linear(512, 256, init='he')
        self._modules['fc3'] = self.fc3

        self.relu3 = ReLU()
        self._modules['relu3'] = self.relu3

        self.dropout3 = Dropout(0.3)
        self._modules['dropout3'] = self.dropout3

        # Xavier for output layer
        self.fc4 = Linear(256, 5, init='xavier')
        self._modules['fc4'] = self.fc4

        self.softmax = Softmax()
        self._modules['softmax'] = self.softmax

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.dropout3(x)
        x = self.fc4(x)
        x = self.softmax(x)
        return x

    def backward(self, grad_output):
        grad = self.softmax.backward(grad_output)
        grad = self.fc4.backward(grad)
        grad = self.dropout3.backward(grad)
        grad = self.relu3.backward(grad)
        grad = self.fc3.backward(grad)
        grad = self.dropout2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.dropout1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad
