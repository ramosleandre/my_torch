# my_torch

A PyTorch-like neural network library built from scratch with NumPy.

## Installation

```python
import sys
sys.path.insert(0, '/path/to/project')
from my_torch import Tensor, nn, optim
```

## API Reference

### Tensor

```python
from my_torch import Tensor
x = Tensor([[1, 2], [3, 4]], requires_grad=True)
```

### Layers

| Layer | Description |
|-------|-------------|
| `Linear(in, out, init)` | Fully connected layer (init: 'he', 'xavier', 'normal') |
| `Dropout(p)` | Dropout regularization |
| `BatchNorm1d(features)` | Batch normalization |

### Activations

| Activation | Description |
|------------|-------------|
| `ReLU()` | Rectified Linear Unit |
| `LeakyReLU(slope)` | Leaky ReLU |
| `Sigmoid()` | Sigmoid function |
| `Softmax()` | Softmax (dim=-1) |

### Loss Functions

| Loss | Description |
|------|-------------|
| `MSELoss()` | Mean Squared Error |
| `CrossEntropyLoss(from_logits)` | Cross Entropy (set from_logits=False if model has Softmax) |

### Optimizers

```python
from my_torch.optim import SGD, Adam

optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))
```

### LR Schedulers

```python
from my_torch.optim import StepLR, ExponentialLR, ReduceLROnPlateau

StepLR(optimizer, step_size=10, gamma=0.1)
ExponentialLR(optimizer, gamma=0.95)
ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
```

### Gradient Clipping

```python
from my_torch.nn import clip_grad_norm, clip_grad_value

clip_grad_norm(model.parameters(), max_norm=1.0)
clip_grad_value(model.parameters(), clip_value=0.5)
```

### Utilities

```python
from my_torch.utils import DataLoader, save_model, load_model

loader = DataLoader(X, y, batch_size=64, shuffle=True)
save_model(model, 'model.nn')
state = load_model('model.nn')
```

## Structure

```
my_torch/
├── tensor.py           # Tensor class
├── nn/
│   ├── module.py       # Base Module
│   ├── linear.py       # Linear layer
│   ├── sequential.py   # Sequential container
│   ├── activation/     # ReLU, Sigmoid, Softmax, LeakyReLU
│   ├── loss/           # MSELoss, CrossEntropyLoss
│   ├── dropout.py      # Dropout
│   ├── batchnorm.py    # BatchNorm1d
│   └── clip_grad.py    # Gradient clipping
├── optim/
│   ├── sgd.py          # SGD optimizer
│   ├── adam.py         # Adam optimizer
│   └── scheduler.py    # LR schedulers
└── utils/
    ├── dataloader.py   # DataLoader
    ├── save_load.py    # Model serialization
    └── fen_parser.py   # Chess FEN parsing
```

## PyTorch Conformity Tests

All core components are validated against PyTorch:

```bash
pytest test/test_conformity.py -v
```

| Component | Test |
|-----------|------|
| Linear | ✅ Forward matches |
| ReLU | ✅ Forward matches |
| Sigmoid | ✅ Forward matches |
| Softmax | ✅ Forward matches |
| MSELoss | ✅ Loss matches |
| CrossEntropyLoss | ✅ Loss matches |
| BatchNorm1d | ✅ Normalization works |
| SGD | ✅ Step updates weights |
| Adam | ✅ Step updates weights |

## Training Example

```python
from my_torch import Tensor
from my_torch.nn import Linear, ReLU, Dropout, Softmax, CrossEntropyLoss
from my_torch.optim import Adam

# Model
model = Sequential(
    Linear(768, 256, init='he'),
    ReLU(),
    Dropout(0.3),
    Linear(256, 5, init='xavier'),
    Softmax()
)

# Training
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss(from_logits=False)

for epoch in range(epochs):
    for X, y in dataloader:
        pred = model(Tensor(X))
        loss = loss_fn(pred, Tensor(y))
        model.backward(loss_fn.backward())
        optimizer.step()
        optimizer.zero_grad()
```
