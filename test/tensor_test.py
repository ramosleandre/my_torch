import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from my_torch import Tensor, zeros, ones, randn
import numpy as np

# Création
t = Tensor([1, 2, 3])
print(t)
# Tensor([1. 2. 3.])

t = Tensor([[1, 2], [3, 4]])
print(t.shape)
# (2, 2)

# Opérations
a = Tensor([1, 2, 3])
b = Tensor([4, 5, 6])
print(a + b)
# Tensor([5. 7. 9.])

print(a * 2)
# Tensor([2. 4. 6.])

# Matmul
A = Tensor([[1, 2], [3, 4]])
B = Tensor([[5, 6], [7, 8]])
print(A @ B)
# Tensor([[19. 22.] [43. 50.]])

# Fonctions de création
print(zeros(2, 3))
# Tensor([[0. 0. 0.] [0. 0. 0.]])

print(ones(3))
# Tensor([1. 1. 1.])

print(randn(2, 2))
# Tensor([[-0.123  0.456] [0.789 -0.012]])  (valeurs aléatoires)

# Réductions
t = Tensor([[1, 2], [3, 4]])
print(t.sum())
# Tensor(10.0)

print(t.mean())
# Tensor(2.5)

print(t.sum(axis=0))
# Tensor([4. 6.])

# Transpose
print(t.T)
# Tensor([[1. 3.] [2. 4.]])

# Gradient (stockage simple, pas d'autograd)
w = Tensor([[0.1, 0.2], [0.3, 0.4]], requires_grad=True)
print(w.requires_grad)
# True

print(w.grad)
# None

w.grad = np.array([[1, 1], [1, 1]])  # On le set manuellement pendant backward
print(w.grad)
# [[1 1] [1 1]]

w.zero_grad()
print(w.grad)
# None