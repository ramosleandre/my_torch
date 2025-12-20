# MY_TORCH - Neural Network from Scratch

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-green.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Librairie de Deep Learning from scratch (NumPy uniquement) spécialisée pour la classification de positions d'échecs. API inspirée de PyTorch, implémentée entièrement from scratch pour l'apprentissage.

---

## 📖 À Propos

MY_TORCH est une implémentation complète d'une librairie de réseaux de neurones from scratch :

- ✅ **Pure NumPy** - Aucune dépendance ML (pas de TensorFlow/PyTorch)
- ✅ **API PyTorch-like** - Interface familière et intuitive
- ✅ **Spécialisée Échecs** - Architectures et utilitaires pour positions FEN
- ✅ **Pédagogique** - Code clair pour comprendre le fonctionnement interne
- ✅ **Performant** - 89.5% accuracy sur validation (ChessNetFull)

**Caractéristiques** :
- Tensor avec opérations matricielles
- Layers : Linear, Dropout, Sequential
- Activations : ReLU, LeakyReLU, Sigmoid, Softmax
- Loss : MSE, CrossEntropy
- Optimizers : SGD (momentum), Adam
- Data augmentation pour échecs
- Training logger JSON
- Model serialization

---

## 🚀 Quick Start

### Installation

```bash
# Clone le projet
git clone <repo-url>
cd G-CNA-500-LYN-5-1-neuralnetwork-2

# Installer la seule dépendance
pip install numpy

# Build les binaires
make
```

### Utilisation des Binaires

**Analyser des positions** :
```bash
./my_torch_analyzer --predict my_torch_network.nn examples/test_positions.txt
```

**Entraîner un modèle** :
```bash
./my_torch_analyzer --train my_torch_network.nn dataset/dataset_train.txt
```

**Générer des modèles vierges** :
```bash
./my_torch_generator medium 3 my_models
# Crée: my_models_1.nn, my_models_2.nn, my_models_3.nn
```

### Entraînement avec Scripts

```bash
# 1. Préparer le dataset
python scripts/dataset/prepare_dataset.py

# 2. Entraîner un modèle
python scripts/training/train.py --model medium --epochs 50

# 3. Évaluer
python scripts/analysis/evaluate.py ChessNetMedium_*.nn dataset/dataset_test.txt
```

---

## 📁 Structure du Projet

```
G-CNA-500-LYN-5-1-neuralnetwork-2/
│
├── my_torch/                   # Librairie Neural Network
│   ├── tensor.py               # Core: Tensor avec gradients
│   ├── nn/                     # Modules NN (Linear, Dropout, etc.)
│   ├── optim/                  # Optimiseurs (SGD, Adam)
│   ├── models/                 # Architectures pré-configurées
│   └── utils/                  # Dataset, FEN parser, logging
│   └── README.md               📚 Documentation API complète
│
├── scripts/                    # Scripts d'entraînement et analyse
│   ├── dataset/                # prepare_dataset.py, augment_dataset.py
│   ├── training/               # train.py
│   └── analysis/               # evaluate.py, benchmark.py
│   └── README.md               📚 Guide utilisation des scripts
│
├── examples/                   # Demos et notebooks
│   ├── my_torch_demo.ipynb     # Notebook interactif complet
│   └── test_positions.txt      # Positions de test
│   └── README.md               📚 Guide notebooks et exemples
│
├── dataset/                    # Datasets d'échecs
│   ├── dataset_train.txt       # Training set (80%)
│   ├── dataset_test.txt        # Test set (20%)
│   └── checkmate/check/nothing/
│
├── models_weights/             # Modèles sauvegardés
│   └── *.nn                    # Fichiers modèles
│
├── logs/                       # Logs d'entraînement (JSON)
│   └── *.json
│
├── test/                       # Tests unitaires
│   ├── test_activations.py
│   ├── test_loss.py
│   └── ...
│
├── my_torch_analyzer           # Binaire principal (analyse/training)
├── my_torch_generator          # Générateur de modèles vierges
├── Makefile                    # Build system
└── README.md                   📚 Ce fichier
```

**Documentation détaillée** :
- [my_torch/README.md](my_torch/README.md) - API de la librairie
- [scripts/README.md](scripts/README.md) - Utilisation des scripts
- [examples/README.md](examples/README.md) - Notebooks et demos

---

## 🏗️ Build & Compilation

### Makefile

```bash
# Compiler les binaires
make            # Build analyzer et generator

# Tests
make test       # Lancer les tests unitaires

# Nettoyage
make clean      # Supprimer cache Python
make fclean     # Nettoyer cache (préserve les .nn)
make re         # Rebuild complet
```

**Règles disponibles** :
- `make` ou `make all` - Compile les binaires
- `make test` - Execute tous les tests
- `make prepare` - Prépare le dataset
- `make train` - Lance l'entraînement
- `make clean` - Supprime `__pycache__/` et `.pyc`
- `make fclean` - Clean + préserve les modèles `.nn`
- `make re` - Rebuild from scratch

---

### Binaires Générés

**my_torch_analyzer** - Analyseur et entraîneur :
```bash
# Mode prédiction
./my_torch_analyzer --predict MODEL.nn POSITIONS.txt

# Mode entraînement
./my_torch_analyzer --train MODEL.nn DATASET.txt [--save OUTPUT.nn]
```

**my_torch_generator** - Générateur de modèles :
```bash
./my_torch_generator ARCHITECTURE COUNT [PREFIX]

# Architectures: simple, medium, full
# Exemple:
./my_torch_generator medium 5 my_models
```

---

## 📊 Résultats & Performances

### Métriques du Notebook Demo

**ChessNetFull** (1.4M paramètres) - 20 epochs :
- **Train Loss** : 0.2656
- **Train Accuracy** : 95.50%
- **Val Accuracy** : 89.50% (best @ epoch 19)
- **Training Time** : ~26 minutes (CPU)

**Détails** :
```
Final train loss: 0.2656
Final train acc:  0.9550
Final val acc:    0.8920
Best val acc:     0.8950 (epoch 19)
```

### Architectures Disponibles

| Modèle | Params | Classes | Accuracy* | Vitesse |
|--------|--------|---------|-----------|---------|
| **ChessNetSimple** | ~270k | 2 | ~85% | Rapide |
| **ChessNetMedium** | ~680k | 3 | ~89% | Moyen |
| **ChessNetFull** | ~1.4M | 5 | ~90% | Lent |

*Accuracy approximative sur validation

**Classes** :
- **2 classes** : Check, Nothing
- **3 classes** : Checkmate, Check, Nothing
- **5 classes** : Checkmate W/B, Check W/B, Nothing

---

## 🔧 Développement

### Tests Unitaires

```bash
# Tous les tests
make test

# Test spécifique
python test/test_activations.py

# Avec coverage
pip install coverage
coverage run -m unittest discover test
coverage report
```

**Tests disponibles** :
- `test_activations.py` - ReLU, Sigmoid, Softmax
- `test_loss.py` - MSE, CrossEntropy
- `test_optimizers.py` - SGD, Adam
- `linear_test.py` - Linear layer
- `tensor_test.py` - Tensor operations

---

### Contribution

Structure recommandée pour ajouter des features :

1. **Nouvelle activation** : `my_torch/nn/activation/my_activation.py`
2. **Nouvel optimiseur** : `my_torch/optim/my_optimizer.py`
3. **Nouveau modèle** : `my_torch/models/my_model.py`
4. **Tests** : `test/test_my_feature.py`

Voir [my_torch/TODO.md](my_torch/TODO.md) pour la roadmap.

---

## 📚 Documentation Complète

### Guides Détaillés

- **[my_torch/README.md](my_torch/README.md)** - API de la librairie
  - Tensor, Modules NN, Optimizers
  - Exemples de code complets
  - Architectures détaillées
  - Best practices

- **[scripts/README.md](scripts/README.md)** - Scripts d'entraînement
  - prepare_dataset.py, augment_dataset.py
  - train.py avec tous les arguments
  - evaluate.py, benchmark.py
  - Workflows complets

- **[examples/README.md](examples/README.md)** - Demos et notebook
  - my_torch_demo.ipynb (workflow complet)
  - test_positions.txt
  - Guide d'apprentissage
  - Troubleshooting

---

### Exemples Rapides

**Créer et entraîner un modèle** :
```python
from my_torch.models import ChessNetMedium
from my_torch.optim import Adam
from my_torch.nn import CrossEntropyLoss
from my_torch.utils.dataset import load_dataset

# Charger données
X_train, y_train = load_dataset('dataset/dataset_train.txt')

# Créer modèle
model = ChessNetMedium(768)
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss()

# Entraîner
for epoch in range(20):
    # ... training loop ...
    pass
```

Voir [my_torch/README.md](my_torch/README.md) pour l'exemple complet.

---

## 🎯 Workflows Recommandés

### Workflow 1: Entraînement Basique

```bash
# 1. Préparer dataset
python scripts/dataset/prepare_dataset.py

# 2. Entraîner
python scripts/training/train.py --model medium --epochs 50

# 3. Évaluer
python scripts/analysis/evaluate.py ChessNetMedium_*.nn dataset/dataset_test.txt
```

---

### Workflow 2: Avec Augmentation

```bash
# 1. Préparer dataset
python scripts/dataset/prepare_dataset.py

# 2. Entraîner avec augmentation
python scripts/training/train.py --model large --augment 3 --epochs 100

# 3. Évaluer avec matrice de confusion
python scripts/analysis/evaluate.py ChessNetLarge_*.nn dataset/dataset_test.txt --confusion-matrix
```

---

### Workflow 3: Comparaison de Modèles

```bash
# Entraîner plusieurs modèles
python scripts/training/train.py --model little --epochs 50
python scripts/training/train.py --model medium --epochs 50
python scripts/training/train.py --model large --epochs 50

# Comparer
python scripts/analysis/benchmark.py --dashboard --save benchmarks
```

---

## 🐛 Troubleshooting

**Problème** : `ModuleNotFoundError: No module named 'my_torch'`
**Solution** : Lancer depuis la racine du projet
```bash
cd /path/to/G-CNA-500-LYN-5-1-neuralnetwork-2
python scripts/training/train.py ...
```

**Problème** : Mémoire insuffisante
**Solution** : Réduire batch size ou taille du dataset
```bash
python scripts/training/train.py --model medium --batch-size 32
```

**Problème** : Accuracy faible (<70%)
**Solution** : Augmenter epochs, utiliser augmentation, modèle plus grand
```bash
python scripts/training/train.py --model large --augment 3 --epochs 100
```

---

## 📝 Licence

MIT License - Voir LICENSE pour détails.

---

## 🙏 Remerciements

**Inspirations** :
- PyTorch - https://pytorch.org/
- NumPy - https://numpy.org/

**Papers** :
- He initialization - https://arxiv.org/abs/1502.01852
- Adam optimizer - https://arxiv.org/abs/1412.6980
- Dropout - https://jmlr.org/papers/v15/srivastava14a.html

---

## 📞 Support

- Issues : https://github.com/your-repo/issues
- Documentation : Voir README dans chaque dossier

---

**Dernière mise à jour** : 2025-12-20
**Version** : 1.0.0
