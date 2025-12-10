#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test complet des imports my_torch avec exemples d'utilisation
"""

import numpy as np

print("=" * 60)
print("TEST COMPLET MY_TORCH - IMPORTS ET UTILISATION")
print("=" * 60)

# ============================================================================
# TEST 1: Import de base
# ============================================================================
print("\n[TEST 1] Imports de base")
print("-" * 60)

import my_torch
import my_torch.nn as nn
import my_torch.optim as optim

print(f"✅ my_torch version: {my_torch.__version__}")
print(f"✅ my_torch.nn disponible")
print(f"✅ my_torch.optim disponible")

# ============================================================================
# TEST 2: Classe Tensor (la seule qui existe vraiment pour l'instant)
# ============================================================================
print("\n[TEST 2] Classe Tensor")
print("-" * 60)

from my_torch import Tensor

# Creer un tensor
t1 = Tensor([1, 2, 3, 4, 5])
print(f"✅ Tensor cree: {t1}")
print(f"   Shape: {t1.shape}")
print(f"   Data: {t1.data}")
print(f"   Requires grad: {t1.requires_grad}")

# Tensor avec gradient
t2 = Tensor([[1, 2], [3, 4]], requires_grad=True)
print(f"\n✅ Tensor avec gradient: {t2}")
print(f"   Shape: {t2.shape}")
print(f"   Gradient: {t2.grad}")

# Tester zero_grad
t2.grad = np.array([[1, 1], [1, 1]])
print(f"\n   Apres avoir mis un gradient: {t2.grad}")
t2.zero_grad()
print(f"   Apres zero_grad(): {t2.grad}")

# ============================================================================
# TEST 3: Imports de classes (qui n'existent pas encore)
# ============================================================================
print("\n[TEST 3] Classes nn (pas encore implementees)")
print("-" * 60)

classes_to_test = [
    ('Module', nn.Module),
    ('Linear', nn.Linear),
    ('ReLU', nn.ReLU),
    ('Sigmoid', nn.Sigmoid),
    ('Softmax', nn.Softmax),
    ('MSELoss', nn.MSELoss),
    ('CrossEntropyLoss', nn.CrossEntropyLoss),
]

for name, cls in classes_to_test:
    if cls is None:
        print(f"⚠️  {name}: None (pas encore implementee)")
    else:
        print(f"❌ {name}: {cls} (fichier vide, pas de classe definie)")

# ============================================================================
# TEST 4: Imports optimizers (pas encore implementes)
# ============================================================================
print("\n[TEST 4] Classes optim (pas encore implementees)")
print("-" * 60)

optim_to_test = [
    ('Optimizer', optim.Optimizer),
    ('SGD', optim.SGD),
    ('Adam', optim.Adam),
]

for name, cls in optim_to_test:
    if cls is None:
        print(f"⚠️  {name}: None (pas encore implementee)")
    else:
        print(f"❌ {name}: {cls} (fichier vide, pas de classe definie)")

# ============================================================================
# TEST 5: Exemple de ce que vous pourrez faire plus tard
# ============================================================================
print("\n[TEST 5] Exemple d'utilisation future (quand tout sera code)")
print("-" * 60)

print("""
Quand vous aurez code toutes les classes, vous pourrez faire:

import my_torch.nn as nn
import my_torch.optim as optim

# Creer un reseau
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 5),
    nn.Softmax()
)

# Loss et optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
for epoch in range(100):
    # Forward
    output = model(input_data)
    loss = loss_fn(output, target)

    # Backward
    grad = loss_fn.backward()
    model.backward(grad)

    # Update
    optimizer.step()
    optimizer.zero_grad()
""")

# ============================================================================
# RESUME
# ============================================================================
print("\n" + "=" * 60)
print("RESUME")
print("=" * 60)
print(f"✅ my_torch module: OK")
print(f"✅ my_torch.Tensor: OK et FONCTIONNEL !")
print(f"⚠️  my_torch.nn.*: imports OK mais classes pas implementees")
print(f"⚠️  my_torch.optim.*: imports OK mais classes pas implementees")
print("\n👉 PROCHAINE ETAPE: Coder les classes une par une !")
print("   Ordre recommande:")
print("   1. Module (base class)")
print("   2. Linear")
print("   3. ReLU")
print("   4. MSELoss")
print("   5. SGD")
print("   6. Test avec un petit reseau !")
print("=" * 60)
