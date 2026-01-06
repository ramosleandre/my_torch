# my_torch - Guide de Démarrage

## Quick Start

```python
# 1. Créer un modèle
from my_torch.nn import Sequential, Linear, ReLU, Softmax

model = Sequential(
    Linear(768, 256),
    ReLU(),
    Linear(256, 5),
    Softmax()
)

# 2. Entraîner
from my_torch.optim import Adam
from my_torch.nn import CrossEntropyLoss

optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss(from_logits=False)

pred = model.forward(x)
loss = loss_fn.forward(pred, y)
model.backward(loss_fn.backward())
optimizer.step()
optimizer.zero_grad()

# 3. Sauvegarder
from my_torch.utils import save_model
save_model(model, 'model.nn')
```

## Structure

```
my_torch/
├── tensor.py         # Tensor avec gradient
├── nn/
│   ├── linear.py     # Couche Linear
│   ├── sequential.py # Container Sequential
│   ├── activation/   # ReLU, Sigmoid, Softmax
│   ├── loss/         # MSE, CrossEntropy
│   ├── dropout.py    # Dropout
│   ├── batchnorm.py  # BatchNorm1d
│   └── attention.py  # SimpleAttention (bonus)
├── optim/
│   ├── sgd.py        # SGD + Momentum
│   ├── adam.py       # Adam
│   └── scheduler.py  # LR Schedulers
└── utils/
    ├── dataloader.py # DataLoader
    └── save_load.py  # save_model, load_model
```

## Différences avec PyTorch

| PyTorch | my_torch |
|---------|----------|
| `model(x)` | `model.forward(x)` |
| `loss.backward()` | `model.backward(loss_fn.backward())` |
| Autograd automatique | Backward manuel |
| GPU support | CPU only (NumPy) |
