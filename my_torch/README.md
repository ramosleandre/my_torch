# MY_TORCH - API Documentation

Librairie de Deep Learning from scratch inspirée de PyTorch, spécialisée pour la classification de positions d'échecs.

## 📦 Installation

Aucune installation requise - Pure NumPy !

```bash
pip install numpy  # Seule dépendance
```

## 🏗️ Architecture de la Librairie

```
my_torch/
├── tensor.py              # Core: Tensor avec gradients
├── device.py              # Device management (CPU/CUDA)
├── __init__.py            # Exports publics
├── nn/                    # Modules de réseaux de neurones
│   ├── __init__.py
│   ├── module.py          # Classe base Module
│   ├── linear.py          # Couche Linear (FC)
│   ├── sequential.py      # Container Sequential
│   ├── dropout.py         # Dropout regularization
│   ├── activation/        # Fonctions d'activation
│   │   ├── relu.py        # ReLU
│   │   ├── leakyrelu.py   # LeakyReLU
│   │   ├── sigmoid.py     # Sigmoid
│   │   └── softmax.py     # Softmax
│   └── loss/              # Fonctions de loss
│       ├── mse.py         # MSE Loss
│       └── crossentropy.py  # Cross Entropy Loss
├── optim/                 # Optimiseurs
│   ├── __init__.py
│   ├── optimizer.py       # Classe base Optimizer
│   ├── sdg.py            # SGD (+ momentum)
│   └── adam.py           # Adam optimizer
├── models/                # Architectures pré-configurées
│   └── chess_net.py      # ChessNet (Simple/Medium/Full)
└── utils/                 # Utilitaires
    ├── __init__.py
    ├── dataset.py         # Dataset loading
    ├── fen_parser.py      # FEN → Tensor conversion
    ├── data_augmentation.py  # Augmentation échecs
    ├── logger.py          # Training logger
    └── save_load.py       # Model serialization
```

---

## 🔧 API Principale

### Tensor - Core Data Structure

La classe `Tensor` est le wrapper autour des arrays NumPy avec support pour les gradients.

```python
from my_torch.tensor import Tensor

# Création de tenseurs
x = Tensor([[1, 2], [3, 4]], requires_grad=True)
y = Tensor.randn(3, 5)  # Tensor aléatoire N(0, 0.01)
z = Tensor.zeros(2, 3)  # Tensor de zéros
ones = Tensor.ones(4, 4)  # Tensor de uns

# Opérations mathématiques
a = x + y  # Addition
b = x - y  # Soustraction
c = x * y  # Multiplication élément par élément
d = x / y  # Division
e = x @ y  # Multiplication matricielle

# Opérations de réduction
mean = x.mean()  # Moyenne
sum_val = x.sum()  # Somme
max_val = x.max()  # Maximum

# Autres opérations
x_t = x.T  # Transposée
x_reshaped = x.reshape(4, 1)  # Redimensionner
x_exp = x.exp()  # Exponentielle
x_log = x.log()  # Logarithme

# Gradients
loss = (x * y).mean()
# Note: backward() manuel (pas d'autograd automatique)
x.zero_grad()  # Réinitialiser gradients

# Conversion
numpy_array = x.numpy()  # Retourner NumPy array
scalar = x.item()  # Valeur scalaire (pour tenseur 1-élément)
```

**Attributs** :
- `data` : np.ndarray (dtype=float32)
- `grad` : Gradients (None par défaut)
- `requires_grad` : Boolean pour activer les gradients
- `shape` : Propriété retournant la forme

---

### Modules NN - Construction de Modèles

#### Module Base

Toutes les couches héritent de `Module`.

```python
from my_torch.nn import Module

class MyCustomLayer(Module):
    def __init__(self):
        super().__init__()
        # Initialiser paramètres

    def forward(self, input):
        # Forward pass
        return output

    def backward(self, grad_output):
        # Backward pass
        return grad_input

# Méthodes disponibles:
model = MyCustomLayer()
params = model.parameters()  # Iterator sur les paramètres
model.zero_grad()  # Reset tous les gradients
model.train()  # Mode training
model.eval()  # Mode evaluation
```

---

#### Linear Layer

Couche fully-connected avec plusieurs modes d'initialisation.

```python
from my_torch.nn import Linear

# Création
fc = Linear(in_features=768, out_features=512, bias=True, init='he')

# Modes d'initialisation:
# - 'xavier' : std = sqrt(2 / (in + out)) - Pour Sigmoid/Tanh
# - 'he'     : std = sqrt(2 / in) - Pour ReLU (défaut recommandé)
# - 'normal' : std = 0.01 - Initialisation simple

# Forward pass
x = Tensor(batch_data)  # shape: (batch_size, 768)
output = fc.forward(x)  # shape: (batch_size, 512)

# Backward pass
grad_input = fc.backward(grad_output)

# Paramètres
for param in fc.parameters():
    print(param.shape)  # Accès aux poids et biais
```

**Architecture** : `y = x @ W.T + b`

---

#### Fonctions d'Activation

**ReLU** :
```python
from my_torch.nn import ReLU

relu = ReLU()
output = relu.forward(input)  # max(0, x)
grad = relu.backward(grad_output)  # grad * (input > 0)
```

**LeakyReLU** :
```python
from my_torch.nn import LeakyReLU

leaky_relu = LeakyReLU(negative_slope=0.01)
output = leaky_relu.forward(input)  # x if x > 0 else negative_slope * x
```

**Sigmoid** :
```python
from my_torch.nn import Sigmoid

sigmoid = Sigmoid()
output = sigmoid.forward(input)  # 1 / (1 + exp(-x))
```

**Softmax** :
```python
from my_torch.nn import Softmax

softmax = Softmax(axis=-1)
output = softmax.forward(input)  # exp(x_i) / sum(exp(x_j))
# Retourne une distribution de probabilité (somme = 1)
```

---

#### Dropout - Régularisation

```python
from my_torch.nn import Dropout

dropout = Dropout(p=0.3)  # Désactive 30% des neurones

# Training mode
dropout.train()
output = dropout.forward(input)  # Applique masque aléatoire * scale

# Evaluation mode
dropout.eval()
output = dropout.forward(input)  # Passe-tout (pas de dropout)
```

---

#### Sequential - Container

Empile plusieurs couches pour créer un modèle.

```python
from my_torch.nn import Sequential, Linear, ReLU, Dropout

model = Sequential(
    Linear(768, 512, init='he'),
    ReLU(),
    Dropout(0.3),
    Linear(512, 256, init='he'),
    ReLU(),
    Dropout(0.3),
    Linear(256, 128, init='he'),
    ReLU(),
    Linear(128, 3, init='xavier')  # Output layer
)

# Forward pass
x = Tensor(batch_data)
output = model(x)  # Équivalent à model.forward(x)

# Backward pass
grad_input = model.backward(grad_output)

# Ajout dynamique de couches
model.add(Softmax())

# Accès aux paramètres
for param in model.parameters():
    # Tous les paramètres de toutes les couches
    pass
```

---

#### Loss Functions

**MSELoss** - Mean Squared Error :
```python
from my_torch.nn import MSELoss

loss_fn = MSELoss()

# Forward
prediction = model(x)  # shape: (batch_size, num_features)
target = Tensor(y_true)
loss = loss_fn.forward(prediction, target)  # Scalaire

# Backward
grad = loss_fn.backward()  # (2/N) * (prediction - target)
```

**Utilisation** : Régression, prédictions continues

---

**CrossEntropyLoss** - Classification :
```python
from my_torch.nn import CrossEntropyLoss

loss_fn = CrossEntropyLoss(from_logits=False)
# from_logits=True: Applique softmax automatiquement
# from_logits=False: Attend des probabilités (après softmax)

# Forward
prediction = model(x)  # shape: (batch_size, num_classes)
target = Tensor(y_labels)  # shape: (batch_size, 1) - Indices des classes
loss = loss_fn.forward(prediction, target)  # Scalaire

# Backward
grad = loss_fn.backward()  # (pred_proba - target_onehot) / batch_size
```

**Utilisation** : Classification multi-classe (échecs: Checkmate/Check/Nothing)

**Formats acceptés pour target** :
- Indices : `[0, 2, 1, 0]` (labels de classe)
- One-hot : `[[1,0,0], [0,0,1], [0,1,0], [1,0,0]]`

---

### Optimiseurs

#### SGD - Stochastic Gradient Descent

```python
from my_torch.optim import SGD

optimizer = SGD(
    model.parameters(),
    lr=0.01,           # Learning rate
    momentum=0.9,      # Momentum (0 = pas de momentum)
    weight_decay=0.0   # Régularisation L2 (0 = pas de régularisation)
)

# Training loop
for epoch in range(epochs):
    # Forward
    pred = model(x)
    loss = loss_fn.forward(pred, y)

    # Backward
    grad = loss_fn.backward()
    model.backward(grad)

    # Update weights
    optimizer.step()

    # Reset gradients
    optimizer.zero_grad()
```

**Formule** :
```
v = momentum * v + grad  # Velocity
w = w - lr * (v + weight_decay * w)
```

**Hyperparamètres recommandés** :
- `lr=0.01`, `momentum=0.9` : Configuration standard
- `weight_decay=1e-5` : Régularisation légère

---

#### Adam - Adaptive Moment Estimation

```python
from my_torch.optim import Adam

optimizer = Adam(
    model.parameters(),
    lr=0.001,              # Learning rate (plus petit que SGD)
    betas=(0.9, 0.999),    # (beta1, beta2) pour les moments
    eps=1e-8,              # Stabilité numérique
    weight_decay=0.0       # Régularisation L2
)

# Même loop que SGD
```

**Formule** :
```
m = beta1 * m + (1 - beta1) * grad           # 1er moment
v = beta2 * v + (1 - beta2) * grad^2         # 2ème moment
m_hat = m / (1 - beta1^t)                    # Correction biais
v_hat = v / (1 - beta2^t)
w = w - lr * m_hat / (sqrt(v_hat) + eps)
```

**Recommandation** : Adam est généralement le meilleur choix par défaut.

---

### Modèles Pré-configurés - Chess Nets

Architectures spécifiques pour la classification de positions d'échecs.

#### ChessNetSimple (2 classes)

```python
from my_torch.models import ChessNetSimple

model = ChessNetSimple(input_size=768)

# Architecture:
# 768 → 256 (He init) + Dropout(0.3)
# ReLU
# 256 → 128 (He init)
# ReLU
# 128 → 2 (Xavier init)
# Softmax

# Classes: Check (1) ou Nothing (0)
# Paramètres: ~270k
```

---

#### ChessNetMedium (3 classes)

```python
from my_torch.models import ChessNetMedium

model = ChessNetMedium(input_size=768)

# Architecture:
# 768 → 512 (He init) + Dropout(0.3)
# ReLU
# 512 → 256 (He init) + Dropout(0.3)
# ReLU
# 256 → 128 (He init)
# ReLU
# 128 → 3 (Xavier init)
# Softmax

# Classes: Nothing (0), Check (1), Checkmate (2)
# Paramètres: ~680k
```

---

#### ChessNetFull (5 classes)

```python
from my_torch.models import ChessNetFull

model = ChessNetFull(input_size=768)

# Architecture:
# 768 → 1024 (He init) + Dropout(0.4)
# ReLU
# 1024 → 512 (He init) + Dropout(0.4)
# ReLU
# 512 → 256 (He init) + Dropout(0.3)
# ReLU
# 256 → 5 (Xavier init)
# Softmax

# Classes: Nothing (0), Check White/Black (1/2), Checkmate White/Black (3/4)
# Paramètres: ~1.4M
```

---

### Utilitaires Dataset

#### Chargement de Dataset

```python
from my_torch.utils.dataset import load_dataset

# Charger dataset avec labels
X, y = load_dataset('dataset_train.txt')
# X.shape = (N, 768) - Features (positions d'échecs encodées)
# y.shape = (N,) - Labels (0, 1, 2)

# Pour prédiction (sans labels)
from my_torch.utils.dataset import load_predict_dataset
X, fens = load_predict_dataset('test_positions.txt')
# fens: Liste des FEN strings originaux
```

**Format du fichier** :
```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing
8/8/8/1p1p2p1/q1p5/8/K1k5/8 w - - 4 70 Checkmate Black
```

**Mapping des labels** :
```python
LABEL_MAP = {
    'Nothing': 0,
    'Check': 1, 'Check White': 1, 'Check Black': 1,
    'Checkmate': 2, 'Checkmate White': 2, 'Checkmate Black': 2,
}
```

---

#### FEN Parser

Convertit les positions FEN (Forsyth-Edwards Notation) en tenseurs.

```python
from my_torch.utils.fen_parser import fen_to_tensor

fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
tensor = fen_to_tensor(fen)  # shape: (768,)

# Format du tenseur:
# 12 plans de 8x8 (one-hot encoding)
# Plans 0-5: Pièces blanches (P, N, B, R, Q, K)
# Plans 6-11: Pièces noires (p, n, b, r, q, k)
# Flattened: 12 * 64 = 768 dimensions
```

**Représentation simplifiée** :
```python
from my_torch.utils.fen_parser import fen_to_simple_tensor

tensor = fen_to_simple_tensor(fen)  # shape: (64,)
# Représentation 8x8 flattened avec valeurs entières
# Blanc: 1-6, Noir: -1 à -6, Vide: 0
```

---

#### Data Augmentation

Transformations spécifiques pour les échecs.

```python
from my_torch.utils.data_augmentation import (
    augment_batch,
    flip_horizontal,
    rotate_180,
    add_noise
)

# Augmenter un batch complet
X_aug, y_aug = augment_batch(X, y, augmentation_factor=3)
# Factor 1: Pas d'augmentation
# Factor 2: Original + flip horizontal
# Factor 3: + bruit gaussien
# Factor 4: + rotation 180°

# Transformations individuelles
X_flipped = flip_horizontal(X)  # Miroir vertical (a1 ↔ h1)
X_rotated = rotate_180(X)  # Rotation 180° + swap couleurs
X_noisy = add_noise(X, noise_level=0.01)  # Bruit gaussien
```

**Note** : La rotation 180° swap aussi les couleurs (blanc ↔ noir) car la position est équivalente du point de vue de l'adversaire.

---

#### Training Logger

Enregistre les métriques d'entraînement en JSON.

```python
from my_torch.utils import TrainingLogger

# Créer logger
config = {
    'model': 'medium',
    'learning_rate': 0.001,
    'batch_size': 64,
    'optimizer': 'adam'
}
logger = TrainingLogger(
    model_name='chess_medium',
    log_dir='logs',
    config=config
)

# Enregistrer une epoch
for epoch in range(epochs):
    # ... training ...
    logger.log_epoch(
        epoch=epoch+1,
        train_loss=train_loss,
        train_acc=train_acc,
        val_loss=val_loss,
        val_acc=val_acc,
        lr=current_lr,
        custom_metric=custom_value  # Métriques additionnelles
    )

# Sauvegarder logs
log_file = logger.save()  # Retourne chemin du fichier JSON
print(f"Logs saved to: {log_file}")

# Afficher résumé
logger.print_summary()
```

**Format du fichier JSON** :
```json
{
  "model_name": "chess_medium",
  "config": {...},
  "timestamp": "2025-12-20T10:30:00",
  "epochs": [
    {"epoch": 1, "train_loss": 0.5, "train_acc": 0.75, "val_acc": 0.72},
    {"epoch": 2, "train_loss": 0.4, "train_acc": 0.82, "val_acc": 0.79}
  ],
  "training_time_seconds": 1567.3
}
```

---

#### Sauvegarde/Chargement de Modèles

```python
from my_torch.utils import save_model, load_model

# Sauvegarder un modèle
model = ChessNetMedium(768)
# ... entraîner le modèle ...
save_model(model, 'my_chess_model.nn')

# Charger un modèle
state = load_model('my_chess_model.nn')

# state contient:
# - 'class_name': Nom de la classe du modèle
# - 'parameters': Dict des paramètres (weights, biases)
# - Modules imbriqués

# Reconstruction manuelle (pour l'instant)
# TODO: Auto-reconstruction à partir du state
```

**Format** : Pickle/NumPy avec structure hiérarchique

---

## 🎓 Exemple Complet - Training Pipeline

Workflow complet de A à Z.

```python
import numpy as np
from my_torch.tensor import Tensor
from my_torch.models import ChessNetMedium
from my_torch.nn import CrossEntropyLoss
from my_torch.optim import Adam
from my_torch.utils import save_model, TrainingLogger
from my_torch.utils.dataset import load_dataset
from my_torch.utils.data_augmentation import augment_batch

# ============================================
# 1. Charger les données
# ============================================
print("Loading datasets...")
X_train, y_train = load_dataset('dataset/dataset_train.txt')
X_val, y_val = load_dataset('dataset/dataset_test.txt')

print(f"Train: {len(X_train)} samples")
print(f"Val: {len(X_val)} samples")

# ============================================
# 2. Augmentation (optionnel)
# ============================================
print("Augmenting data...")
X_train_aug, y_train_aug = augment_batch(X_train, y_train, augmentation_factor=2)
print(f"Augmented: {len(X_train_aug)} samples")

# ============================================
# 3. Créer le modèle
# ============================================
print("Creating model...")
model = ChessNetMedium(input_size=768)
model.train()

print(f"Model parameters: {sum(p.data.size for p in model.parameters())}")

# ============================================
# 4. Setup training
# ============================================
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss(from_logits=False)

config = {
    'model': 'ChessNetMedium',
    'optimizer': 'adam',
    'learning_rate': 0.001,
    'batch_size': 64,
    'epochs': 20
}
logger = TrainingLogger('chess_medium', log_dir='logs', config=config)

# ============================================
# 5. Fonction d'évaluation
# ============================================
def evaluate(model, X, y, batch_size=100):
    model.eval()
    correct = 0
    total = 0

    for i in range(0, len(X), batch_size):
        batch_X = X[i:i+batch_size]
        batch_y = y[i:i+batch_size]

        x_tensor = Tensor(batch_X)
        pred = model(x_tensor)

        pred_classes = np.argmax(pred.data, axis=1)
        correct += np.sum(pred_classes == batch_y)
        total += len(batch_y)

    model.train()
    return correct / total

# ============================================
# 6. Boucle d'entraînement
# ============================================
print("\nStarting training...")
batch_size = 64
epochs = 20
best_val_acc = 0

for epoch in range(epochs):
    # Shuffle data
    indices = np.random.permutation(len(X_train_aug))
    X_shuffled = X_train_aug[indices]
    y_shuffled = y_train_aug[indices]

    total_loss = 0
    num_batches = 0

    # Training loop
    for i in range(0, len(X_train_aug), batch_size):
        batch_X = X_shuffled[i:i+batch_size]
        batch_y = y_shuffled[i:i+batch_size]

        # Convert to tensors
        x_tensor = Tensor(batch_X)
        y_tensor = Tensor(batch_y.reshape(-1, 1))

        # Forward
        pred = model(x_tensor)
        loss = loss_fn.forward(pred, y_tensor)

        # Backward
        grad = loss_fn.backward()
        model.backward(grad)

        # Update
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.data
        num_batches += 1

    # Metrics
    avg_loss = total_loss / num_batches
    train_acc = evaluate(model, X_train[:5000], y_train[:5000])
    val_acc = evaluate(model, X_val, y_val)

    # Log
    logger.log_epoch(
        epoch=epoch+1,
        train_loss=avg_loss,
        train_acc=train_acc,
        val_acc=val_acc
    )

    print(f"Epoch {epoch+1}/{epochs} - "
          f"Loss: {avg_loss:.4f} - "
          f"Train Acc: {train_acc:.4f} - "
          f"Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_model(model, 'chess_medium_best.nn')
        print(f"  → Best model saved (val_acc: {val_acc:.4f})")

# ============================================
# 7. Sauvegarde finale
# ============================================
save_model(model, 'chess_medium_final.nn')
log_file = logger.save()
logger.print_summary()

print(f"\n✓ Training complete!")
print(f"✓ Best val accuracy: {best_val_acc:.4f}")
print(f"✓ Logs saved to: {log_file}")
```

**Résultats attendus** :
- 20 epochs : ~25-30 minutes (CPU)
- Train accuracy : ~95%
- Val accuracy : ~89%

---

## 📊 Architectures Détaillées

### ChessNetSimple (2 classes)
```
Input: (batch_size, 768)
    ↓
Linear(768 → 256, init='he')
Dropout(p=0.3)
ReLU()
    ↓
Linear(256 → 128, init='he')
ReLU()
    ↓
Linear(128 → 2, init='xavier')
Softmax(axis=-1)
    ↓
Output: (batch_size, 2)

Paramètres: ~270,000
Classes: Check (1), Nothing (0)
```

---

### ChessNetMedium (3 classes)
```
Input: (batch_size, 768)
    ↓
Linear(768 → 512, init='he')
Dropout(p=0.3)
ReLU()
    ↓
Linear(512 → 256, init='he')
Dropout(p=0.3)
ReLU()
    ↓
Linear(256 → 128, init='he')
ReLU()
    ↓
Linear(128 → 3, init='xavier')
Softmax(axis=-1)
    ↓
Output: (batch_size, 3)

Paramètres: ~680,000
Classes: Nothing (0), Check (1), Checkmate (2)
```

---

### ChessNetFull (5 classes)
```
Input: (batch_size, 768)
    ↓
Linear(768 → 1024, init='he')
Dropout(p=0.4)
ReLU()
    ↓
Linear(1024 → 512, init='he')
Dropout(p=0.4)
ReLU()
    ↓
Linear(512 → 256, init='he')
Dropout(p=0.3)
ReLU()
    ↓
Linear(256 → 5, init='xavier')
Softmax(axis=-1)
    ↓
Output: (batch_size, 5)

Paramètres: ~1,400,000
Classes: Nothing (0), Check W/B (1/2), Checkmate W/B (3/4)
```

---

## 🔍 Fonctionnalités Implémentées

### ✅ Core
- [x] **Tensor** : Wrapper NumPy avec opérations matricielles
- [x] **Device** : Placeholder pour CPU/GPU (CPU uniquement pour l'instant)

### ✅ Layers
- [x] **Linear** : Couche fully-connected avec Xavier/He/Normal init
- [x] **Dropout** : Régularisation avec masquage aléatoire
- [x] **Sequential** : Container pour empiler couches

### ✅ Activations
- [x] **ReLU** : Rectified Linear Unit
- [x] **LeakyReLU** : ReLU avec pente négative
- [x] **Sigmoid** : Fonction sigmoïde
- [x] **Softmax** : Normalisation softmax

### ✅ Loss Functions
- [x] **MSELoss** : Mean Squared Error
- [x] **CrossEntropyLoss** : Cross Entropy pour classification

### ✅ Optimizers
- [x] **SGD** : Stochastic Gradient Descent (+ momentum)
- [x] **Adam** : Adaptive Moment Estimation

### ✅ Models
- [x] **ChessNetSimple** : 2 classes (Check/Nothing)
- [x] **ChessNetMedium** : 3 classes (Checkmate/Check/Nothing)
- [x] **ChessNetFull** : 5 classes (avec couleurs)

### ✅ Utils
- [x] **FEN Parser** : Conversion positions d'échecs → tenseurs
- [x] **Dataset Loader** : Chargement de fichiers dataset
- [x] **Data Augmentation** : Flip/Rotate/Noise pour échecs
- [x] **Training Logger** : Suivi métriques JSON
- [x] **Save/Load** : Sérialisation Pickle

---

## ⚠️ Limitations

### Architecture
- **Pas d'autograd automatique** : Backward pass manuel requis
- **CPU uniquement** : Pas de support GPU/CUDA
- **Gradients manuels** : Pas de graphe computationnel

### Fonctionnalités manquantes
- ❌ Batch Normalization / Layer Normalization
- ❌ Convolutions (Conv1d, Conv2d)
- ❌ Recurrent layers (LSTM, GRU, RNN)
- ❌ Attention mechanisms
- ❌ Learning Rate Scheduling
- ❌ Gradient Clipping
- ❌ Mixed Precision Training
- ❌ Plus d'optimiseurs (RMSprop, AdaGrad)

### Performances
- Uniquement NumPy (pas de vectorisation GPU)
- Plus lent que PyTorch/TensorFlow

---

## 💡 Best Practices

### Initialisation des Poids

**He initialization** (pour ReLU) :
```python
Linear(768, 512, init='he')  # Couches cachées avec ReLU
```

**Xavier initialization** (pour Sigmoid/Tanh/Softmax) :
```python
Linear(128, 3, init='xavier')  # Couche de sortie
```

---

### Dropout

Placer après les couches linéaires, avant activation :
```python
Sequential(
    Linear(768, 512),
    Dropout(0.3),  # ← Ici
    ReLU()
)
```

Taux recommandés :
- 0.3 : Couches intermédiaires
- 0.4-0.5 : Couches profondes

---

### Training vs Eval Mode

**Toujours** mettre en mode `eval()` pour l'inférence :
```python
model.train()  # Training (dropout actif)
# ... entraînement ...

model.eval()  # Evaluation (dropout désactivé)
# ... validation/test ...
```

---

### Gradient Management

Toujours reset les gradients après chaque update :
```python
optimizer.step()
optimizer.zero_grad()  # ← Important !
```

---

## 📚 Voir Aussi

- [scripts/README.md](../scripts/README.md) - Documentation des scripts d'entraînement
- [examples/README.md](../examples/README.md) - Notebooks et demos
- [README.md](../README.md) - Documentation principale
- [TODO.md](./TODO.md) - Roadmap et prochaines étapes

---

## 📖 Références

**Inspirations** :
- PyTorch : https://pytorch.org/
- NumPy : https://numpy.org/

**Papers** :
- He initialization : https://arxiv.org/abs/1502.01852
- Xavier initialization : http://proceedings.mlr.press/v9/glorot10a.html
- Adam optimizer : https://arxiv.org/abs/1412.6980
- Dropout : https://jmlr.org/papers/v15/srivastava14a.html

---

**Dernière mise à jour** : 2025-12-20
**Version** : 1.0.0
