# Examples & Demos

Exemples de positions et notebooks interactifs pour découvrir MY_TORCH.

---

## 📂 Contenu

### 1. test_positions.txt

Positions FEN de test avec labels attendus pour validation rapide.

**Contenu** :
- Position initiale (Nothing)
- Ouvertures classiques (Nothing)
- Positions d'échec (Check)
- Positions de mat (Checkmate)

**Format** :
```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3
...
```

---

### 2. my_torch_demo.ipynb

Notebook Jupyter interactif démontrant le workflow complet d'entraînement avec MY_TORCH.

**Contenu du notebook** :

1. **Setup et imports** - Chargement de la librairie
2. **Chargement dataset** - 578k samples train + 144k validation
3. **Data augmentation** - Facteur x2 → 1.1M samples
4. **Création ChessNetFull** - 1.4M paramètres
5. **Configuration entraînement** - Adam, lr=0.001, 20 epochs
6. **Boucle d'entraînement** - Training loop avec logs
7. **Évaluation** - 89.5% val accuracy @ epoch 19
8. **Sauvegarde** - Modèle et logs JSON
9. **Visualisation** - Courbes loss/accuracy
10. **Test prédictions** - Inférence sur samples

**Résultats obtenus** :
- **Train loss** : 0.2656
- **Train accuracy** : 95.50%
- **Val accuracy** : 89.50% (best @ epoch 19)
- **Temps d'entraînement** : ~26 minutes (CPU)

**Métriques** :
```
Final train loss: 0.2656
Final train acc:  0.9550
Final val acc:    0.8920
Best val acc:     0.8950 (epoch 19)
```

---

## 🚀 Utilisation

### Test Rapide avec test_positions.txt

Tester rapidement les prédictions d'un modèle :

```bash
# Prédictions avec le modèle principal
./my_torch_analyzer --predict my_torch_network.nn examples/test_positions.txt

# Comparer plusieurs modèles
./my_torch_analyzer --predict my_torch_network_simple.nn examples/test_positions.txt
./my_torch_analyzer --predict my_torch_network.nn examples/test_positions.txt
./my_torch_analyzer --predict my_torch_network_full.nn examples/test_positions.txt
```

**Sortie attendue** :
```
Position 1: Nothing
Position 2: Nothing
Position 3: Nothing
Position 4: Nothing
Position 5: Check
Position 6: Check
Position 7: Nothing
```

---

### Jupyter Notebook

Installer les dépendances et lancer le notebook :

```bash
# Installer Jupyter et matplotlib
pip install jupyter matplotlib

# Lancer le notebook
jupyter notebook examples/my_torch_demo.ipynb

# Ou avec JupyterLab
pip install jupyterlab
jupyter lab examples/my_torch_demo.ipynb
```

**Navigation du notebook** :
1. Exécuter les cellules dans l'ordre (Shift+Enter)
2. Observer les résultats d'entraînement epoch par epoch
3. Analyser les courbes de convergence
4. Tester les prédictions sur de nouvelles positions

---

## 📊 Résultats Attendus

### test_positions.txt

**Résultats par position** :
- **Positions 1-4** : Nothing (début de partie, ouvertures)
- **Position 5** : Check (dame en h4 attaque le roi)
- **Position 6** : Check (tour vs roi isolé)
- **Position 7** : Nothing (rois seulement, pas d'échec)

**Accuracy attendue** : 100% sur ces positions simples

---

### Notebook Demo

**Convergence** :
- Epochs 1-5 : Apprentissage rapide (70-80% acc)
- Epochs 6-15 : Convergence progressive (80-88% acc)
- Epochs 16-20 : Fine-tuning (88-89.5% acc)

**Overfitting** :
- Train accuracy : 95.50%
- Val accuracy : 89.50%
- Gap : ~6% (acceptable, overfitting minimal)

**Performance par classe** (approximatif) :
- Nothing : ~87%
- Check : ~91%
- Checkmate : ~90%

---

## 🎓 Apprendre MY_TORCH

Le notebook [my_torch_demo.ipynb](./my_torch_demo.ipynb) est le meilleur point de départ pour comprendre :

### 1. Chargement et Préparation des Données

```python
from my_torch.utils.dataset import load_dataset

X_train, y_train = load_dataset('dataset_train.txt')
X_val, y_val = load_dataset('dataset_test.txt')
```

**Apprentissage** :
- Format des données (768 features, labels 0/1/2)
- Split train/validation
- Distribution des classes

---

### 2. Data Augmentation

```python
from my_torch.utils.data_augmentation import augment_batch

X_aug, y_aug = augment_batch(X_train, y_train, augmentation_factor=2)
```

**Apprentissage** :
- Pourquoi augmenter les données
- Transformations d'échecs (flip, rotation)
- Impact sur la taille du dataset

---

### 3. Création et Configuration du Modèle

```python
from my_torch.models import ChessNetFull

model = ChessNetFull(input_size=768)
model.train()
```

**Apprentissage** :
- Architectures disponibles (Simple/Medium/Full)
- Nombre de paramètres
- Mode train vs eval

---

### 4. Training Loop

```python
from my_torch.optim import Adam
from my_torch.nn import CrossEntropyLoss

optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss(from_logits=False)

for epoch in range(epochs):
    # Forward
    pred = model(x)
    loss = loss_fn.forward(pred, y)

    # Backward
    grad = loss_fn.backward()
    model.backward(grad)

    # Update
    optimizer.step()
    optimizer.zero_grad()
```

**Apprentissage** :
- Boucle forward-backward-update
- Gestion des gradients
- Calcul de la loss

---

### 5. Évaluation et Logging

```python
from my_torch.utils import TrainingLogger

logger = TrainingLogger('chess_model')
logger.log_epoch(epoch, train_loss, train_acc, val_acc)
logger.save()
```

**Apprentissage** :
- Métriques à suivre
- Sauvegarde des logs JSON
- Visualisation des résultats

---

### 6. Sauvegarde et Inférence

```python
from my_torch.utils import save_model

save_model(model, 'my_chess_model.nn')
```

**Apprentissage** :
- Format de sauvegarde (.nn)
- Chargement de modèles
- Utilisation pour prédictions

---

## 🔧 Modification du Notebook

### Expérimenter avec les Hyperparamètres

**Learning Rate** :
```python
# Défaut
optimizer = Adam(model.parameters(), lr=0.001)

# Plus rapide (risque d'instabilité)
optimizer = Adam(model.parameters(), lr=0.005)

# Plus lent (convergence plus stable)
optimizer = Adam(model.parameters(), lr=0.0001)
```

---

**Batch Size** :
```python
# Défaut
batch_size = 64

# Plus large (plus rapide mais plus de mémoire)
batch_size = 128

# Plus petit (plus lent mais moins de mémoire)
batch_size = 32
```

---

**Architecture** :
```python
# Medium (défaut dans le notebook)
model = ChessNetMedium(768)

# Simple (plus rapide, moins précis)
model = ChessNetSimple(768)

# Full (plus lent, plus précis)
model = ChessNetFull(768)
```

---

**Augmentation** :
```python
# Sans augmentation
X_train_aug, y_train_aug = X_train, y_train

# Augmentation x2 (défaut)
X_train_aug, y_train_aug = augment_batch(X_train, y_train, 2)

# Augmentation x3 ou x4
X_train_aug, y_train_aug = augment_batch(X_train, y_train, 3)
```

---

## 📈 Améliorer les Résultats

### Obtenir >90% Validation Accuracy

1. **Utiliser ChessNetFull** au lieu de Medium
2. **Augmenter les epochs** (20 → 50)
3. **Appliquer augmentation x3**
4. **Utiliser tout le dataset** (supprimer subsampling)

**Exemple** :
```python
model = ChessNetFull(768)
X_aug, y_aug = augment_batch(X_train, y_train, 3)
epochs = 50
```

---

### Réduire l'Overfitting

1. **Augmenter dropout** (0.3 → 0.4)
2. **Augmenter data augmentation** (x2 → x3)
3. **Utiliser weight decay** :
```python
optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
```

---

### Accélérer l'Entraînement

1. **Réduire la taille du dataset** (déjà fait dans le notebook)
2. **Utiliser un modèle plus petit** (Medium → Simple)
3. **Augmenter batch size** (64 → 128)
4. **Réduire epochs** (20 → 10)

---

## 🐛 Troubleshooting

### Le notebook ne se lance pas

```bash
# Installer Jupyter si pas déjà fait
pip install jupyter

# Vérifier l'installation
jupyter --version

# Lancer depuis la racine du projet
cd /path/to/project
jupyter notebook examples/my_torch_demo.ipynb
```

---

### Erreur "Module not found: my_torch"

Le notebook doit être lancé depuis la racine du projet pour que Python trouve `my_torch/`.

```python
# Vérifier le chemin dans le notebook
import sys
print(sys.path)

# Si nécessaire, ajouter le chemin parent
sys.path.insert(0, '..')
```

---

### Mémoire insuffisante

Réduire la taille du dataset ou le batch size :

```python
# Utiliser subset plus petit
X_train = X_train[:50000]
y_train = y_train[:50000]

# Réduire batch size
batch_size = 32
```

---

## 📚 Voir Aussi

- [my_torch/README.md](../my_torch/README.md) - Documentation complète de l'API
- [scripts/README.md](../scripts/README.md) - Scripts d'entraînement
- [README.md](../README.md) - Documentation principale

---

## 🎯 Prochaines Étapes

Après avoir exploré le notebook :

1. **Entraîner votre propre modèle** avec [scripts/training/train.py](../scripts/training/train.py)
2. **Comparer plusieurs architectures** avec [scripts/analysis/benchmark.py](../scripts/analysis/benchmark.py)
3. **Créer vos propres positions de test** et les évaluer
4. **Modifier les architectures** dans [my_torch/models/chess_net.py](../my_torch/models/chess_net.py)

---

**Dernière mise à jour** : 2025-12-20
