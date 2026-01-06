# my_torch Documentation

Bibliothèque de deep learning from scratch en NumPy.

## Installation

```python
import sys
sys.path.insert(0, '/path/to/project')
from my_torch import Tensor, nn, optim
```

---

## Tensor

```python
from my_torch.tensor import Tensor

x = Tensor([[1, 2], [3, 4]], requires_grad=True)
x.shape      # (2, 2)
x.data       # numpy array
x.grad       # None (pas encore calculé)
```

**Opérations :**
```python
x + y        # Addition
x * y        # Multiplication élément par élément
x @ y        # Produit matriciel
x.T          # Transposée
x.reshape()  # Changer la forme
x.view()     # Alias de reshape
x.transpose(0, 1)  # Échanger les axes
```

---

## Couches

### Linear
```python
from my_torch.nn import Linear

layer = Linear(in_features=768, out_features=256, init='he')
# init: 'he' (ReLU), 'xavier' (Sigmoid/Softmax), 'normal'
```

### Dropout
```python
from my_torch.nn import Dropout

dropout = Dropout(p=0.3)  # 30% des neurones désactivés
```

### BatchNorm1d
```python
from my_torch.nn import BatchNorm1d

bn = BatchNorm1d(num_features=256)
```

---

## Activations

```python
from my_torch.nn import ReLU, LeakyReLU, Sigmoid, Softmax

relu = ReLU()
leaky = LeakyReLU(negative_slope=0.01)
sigmoid = Sigmoid()
softmax = Softmax()
```

---

## Fonctions de Perte

```python
from my_torch.nn import MSELoss, CrossEntropyLoss

mse = MSELoss()
ce = CrossEntropyLoss(from_logits=True)   # Applique softmax
ce = CrossEntropyLoss(from_logits=False)  # Input = probabilités
```

---

## Sequential

```python
from my_torch.nn import Sequential, Linear, ReLU, Softmax

model = Sequential(
    Linear(768, 256, init='he'),
    ReLU(),
    Linear(256, 5, init='xavier'),
    Softmax()
)

output = model.forward(input)
model.backward(grad)
```

---

## Optimiseurs

```python
from my_torch.optim import SGD, Adam

sgd = SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))

optimizer.step()      # Met à jour les poids
optimizer.zero_grad() # Remet les gradients à zéro
```

---

## LR Schedulers

```python
from my_torch.optim import StepLR, ExponentialLR, ReduceLROnPlateau

# Divise LR par 10 tous les 10 epochs
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

# Réduit LR si accuracy stagne
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

scheduler.step(val_acc)  # Appeler après chaque epoch
```

---

## Gradient Clipping

```python
from my_torch.nn import clip_grad_norm, clip_grad_value

clip_grad_norm(model.parameters(), max_norm=1.0)
clip_grad_value(model.parameters(), clip_value=0.5)
```

---

## DataLoader

```python
from my_torch.utils import DataLoader

loader = DataLoader(X, y, batch_size=64, shuffle=True)

for X_batch, y_batch in loader:
    # Entraînement...
```

---

## Save / Load

```python
from my_torch.utils import save_model, load_model

save_model(model, 'model.nn')
state = load_model('model.nn')
```

---

## Exemple Complet

```python
from my_torch.tensor import Tensor
from my_torch.nn import Sequential, Linear, ReLU, Softmax, CrossEntropyLoss
from my_torch.optim import Adam
from my_torch.utils import DataLoader

# Modèle
model = Sequential(
    Linear(768, 256, init='he'),
    ReLU(),
    Linear(256, 5, init='xavier'),
    Softmax()
)

# Entraînement
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss(from_logits=False)

for epoch in range(10):
    for X_batch, y_batch in DataLoader(X, y, batch_size=64):
        pred = model.forward(Tensor(X_batch))
        loss = loss_fn.forward(pred, Tensor(y_batch))
        
        model.backward(loss_fn.backward())
        optimizer.step()
        optimizer.zero_grad()
```
