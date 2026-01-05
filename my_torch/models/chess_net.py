# -*- coding: utf-8 -*-
"""
Chess Network Architectures

small:  768 -> 256 -> 64 -> 5  (~200k params)
medium: 768 -> 512 -> 128 -> 64 -> 5  (~470k params) 
large:  768 -> 512 -> 256 -> 128 -> 64 -> 5  (~570k params)
"""

from ..nn import Module, Linear, ReLU, Dropout, Softmax


class FenSmall(Module):
    """
    Small Architecture: 768 -> 256 -> 64 -> 5
    ~200k params
    """
    def __init__(self, input_size=768):
        super().__init__()
        self.fc1 = Linear(input_size, 256, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.3)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(256, 64, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        self.dropout2 = Dropout(0.3)
        self._modules['dropout2'] = self.dropout2

        self.fc3 = Linear(64, 5, init='xavier')
        self._modules['fc3'] = self.fc3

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
        x = self.softmax(x)
        return x

    def backward(self, grad_output):
        grad = self.softmax.backward(grad_output)
        grad = self.fc3.backward(grad)
        grad = self.dropout2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.dropout1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad


class FenMedium(Module):
    """
    Medium Architecture: 768 -> 512 -> 128 -> 64 -> 5
    ~470k params
    """
    def __init__(self, input_size=768):
        super().__init__()
        self.fc1 = Linear(input_size, 512, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.3)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(512, 128, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        self.dropout2 = Dropout(0.3)
        self._modules['dropout2'] = self.dropout2

        self.fc3 = Linear(128, 64, init='he')
        self._modules['fc3'] = self.fc3

        self.relu3 = ReLU()
        self._modules['relu3'] = self.relu3

        self.dropout3 = Dropout(0.3)
        self._modules['dropout3'] = self.dropout3

        self.fc4 = Linear(64, 5, init='xavier')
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


class FenLarge(Module):
    """
    Large Architecture: 768 -> 512 -> 256 -> 128 -> 64 -> 5
    ~570k params
    """
    def __init__(self, input_size=768):
        super().__init__()
        self.fc1 = Linear(input_size, 1024, init='he')
        self._modules['fc1'] = self.fc1

        self.relu1 = ReLU()
        self._modules['relu1'] = self.relu1

        self.dropout1 = Dropout(0.3)
        self._modules['dropout1'] = self.dropout1

        self.fc2 = Linear(1024, 1024, init='he')
        self._modules['fc2'] = self.fc2

        self.relu2 = ReLU()
        self._modules['relu2'] = self.relu2

        self.dropout2 = Dropout(0.3)
        self._modules['dropout2'] = self.dropout2

        self.fc3 = Linear(1024, 512, init='he')
        self._modules['fc3'] = self.fc3

        self.relu3 = ReLU()
        self._modules['relu3'] = self.relu3

        self.dropout3 = Dropout(0.3)
        self._modules['dropout3'] = self.dropout3

        self.fc4 = Linear(512, 128, init='he')
        self._modules['fc4'] = self.fc4

        self.relu4 = ReLU()
        self._modules['relu4'] = self.relu4

        self.fc5 = Linear(128, 64, init='he')
        self._modules['fc5'] = self.fc5

        self.relu5 = ReLU()
        self._modules['relu5'] = self.relu5

        self.fc6 = Linear(64, 5, init='xavier')
        self._modules['fc6'] = self.fc6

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
        x = self.relu4(x)
        x = self.fc5(x)
        x = self.relu5(x)
        x = self.fc6(x)
        x = self.softmax(x)
        return x

    def backward(self, grad_output):
        grad = self.softmax.backward(grad_output)
        grad = self.fc6.backward(grad)
        grad = self.relu5.backward(grad)
        grad = self.fc5.backward(grad)
        grad = self.relu4.backward(grad)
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
