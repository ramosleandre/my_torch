# Scripts - Guide d'Utilisation

Documentation complète des scripts d'entraînement, de préparation de données et d'analyse.

## 📂 Organisation

```
scripts/
├── dataset/          # Préparation et augmentation des données
│   ├── prepare_dataset.py
│   └── augment_dataset.py
├── training/         # Entraînement des modèles
│   └── train.py
└── analysis/         # Évaluation et benchmarks
    ├── evaluate.py
    └── benchmark.py
```

## 🔄 Pipeline Recommandé

1. **prepare_dataset.py** → Fusionner et split les données
2. **augment_dataset.py** → (Optionnel) Augmenter les données
3. **train.py** → Entraîner un modèle
4. **evaluate.py** → Évaluer le modèle
5. **benchmark.py** → Comparer plusieurs runs

---

## 📋 Référence Complète

### 1. dataset/prepare_dataset.py

**But** : Prépare le dataset initial en fusionnant tous les fichiers de `dataset/` et en les divisant en ensembles d'entraînement/test (80/20).

**Usage** :
```bash
python scripts/dataset/prepare_dataset.py
```

**Arguments** : Aucun

**Outputs** :
- `dataset_full.txt` - Tous les échantillons fusionnés
- `dataset_train.txt` - 80% des données (entraînement)
- `dataset_test.txt` - 20% des données (test)

**Exemple** :
```bash
$ python scripts/dataset/prepare_dataset.py
Loading from dataset/checkmate/...
Loading from dataset/check/...
Loading from dataset/nothing/...
Total samples: 723,019
  - Checkmate: 299,588
  - Check: 249,602
  - Nothing: 173,829
Created dataset_full.txt
Created dataset_train.txt (578,415 samples)
Created dataset_test.txt (144,604 samples)
```

---

### 2. dataset/augment_dataset.py

**But** : Augmente la taille du dataset en appliquant des transformations d'échecs (flip horizontal, rotation 180°, bruit gaussien).

**Usage** :
```bash
python scripts/dataset/augment_dataset.py INPUT [OPTIONS]
```

**Arguments** :
- `INPUT` (positionnel) - Fichier dataset à augmenter
- `--factor` (int, défaut: 2) - Facteur d'augmentation
  - 1 = Pas d'augmentation
  - 2 = Double (original + flip horizontal)
  - 3 = Triple (+ bruit gaussien)
  - 4 = Quadruple (+ rotation 180°)
- `--output` (str, optionnel) - Fichier de sortie personnalisé
- `--verbose` (flag) - Affiche les informations détaillées

**Outputs** :
- `{input}_augmented_x{factor}.txt` - Placeholder texte
- `{input}_augmented_x{factor}.npz` - Données NumPy (X, y)

**Exemples** :
```bash
# Doubler la taille du dataset
python scripts/dataset/augment_dataset.py dataset/dataset_train.txt --factor 2

# Tripler avec sortie personnalisée
python scripts/dataset/augment_dataset.py dataset/dataset_train.txt --factor 3 --output dataset/train_x3.txt

# Quadrupler avec verbosité
python scripts/dataset/augment_dataset.py dataset/dataset_train.txt --factor 4 --verbose
```

**Notes** :
- Les fichiers `.npz` contiennent `X` (features) et `y` (labels)
- Utiliser `np.load('file.npz')` pour charger les données

---

### 3. training/train.py

**But** : Entraîne un réseau de neurones pour la classification de positions d'échecs.

**Usage** :
```bash
python scripts/training/train.py --model MODEL [OPTIONS]
```

**Arguments principaux** :

**Modèle** (REQUIS):
- `--model` : Architecture à utiliser
  - `little` - Petit modèle rapide (256→128) - ~270k params
  - `medium` - Modèle équilibré (512→256→128) - ~680k params
  - `large` - Grand modèle (1024→512→256) - ~1.4M params
  - `pro` - Modèle professionnel (2048→1024→512) - ~3M params

**Données**:
- `--data` (str, défaut: `dataset_train.txt`) - Fichier d'entraînement
- `--val-data` (str, défaut: `dataset_test.txt`) - Fichier de validation
- `--augment` (int, défaut: 1) - Facteur d'augmentation (1=aucune)

**Hyperparamètres**:
- `--epochs` (int, défaut: 50) - Nombre d'epochs
- `--batch-size` (int, défaut: 64) - Taille de batch
- `--lr` (float, défaut: 0.001) - Learning rate
- `--optimizer` (str, défaut: `adam`) - Optimiseur (`adam` ou `sgd`)

**Sauvegarde**:
- `--load` (str, optionnel) - Modèle existant pour continuer l'entraînement
- `--output` (str, optionnel) - Fichier de sortie (défaut: `my_torch_network_{model}.nn`)
- `--save-name` (str, optionnel) - **Nom personnalisé pour le fichier (override output)**

**Logging**:
- `--log-dir` (str, défaut: `logs`) - Dossier pour les logs
- `--name` (str, optionnel) - Nom personnalisé pour la run

**Outputs** :
- `{output}.nn` ou `ChessNet{Model}_ep{X}_loss{Y}_valacc{Z}.nn` - Modèle entraîné
- `logs/{name}_{timestamp}.json` - Logs d'entraînement (métriques par epoch)

**Exemples** :

```bash
# Petit modèle rapide (50 epochs)
python scripts/training/train.py --model little --epochs 50

# Modèle medium avec augmentation de données
python scripts/training/train.py --model medium --augment 3 --epochs 100

# Continuer l'entraînement d'un modèle existant
python scripts/training/train.py --model large --load my_torch_network.nn --epochs 20

# Nom personnalisé pour le fichier de sortie
python scripts/training/train.py --model medium --save-name best_model_v2.nn

# Configuration complète avec hyperparamètres personnalisés
python scripts/training/train.py \
  --model large \
  --data dataset/dataset_train.txt \
  --val-data dataset/dataset_test.txt \
  --epochs 100 \
  --batch-size 128 \
  --lr 0.0005 \
  --optimizer adam \
  --augment 2 \
  --save-name chess_large_final.nn \
  --name "large_final_run"
```

**Nommage automatique** :
- **Sans `--save-name`** : Génère automatiquement un nom avec les métriques
  - Format : `ChessNet{Model}_ep{epochs}_loss{loss:.4f}_valacc{val_acc:.4f}.nn`
  - Exemple : `ChessNetMedium_ep20_loss0.2656_valacc0.8950.nn`
- **Avec `--save-name`** : Utilise le nom spécifié
  - Exemple : `best_model.nn`

**Architecture des modèles** :
- **little** : 768→256→128→{num_classes} (~270k params)
- **medium** : 768→512→256→128→{num_classes} (~680k params)
- **large** : 768→1024→512→256→{num_classes} (~1.4M params)
- **pro** : 768→2048→1024→512→{num_classes} (~3M params)

---

### 4. analysis/evaluate.py

**But** : Évalue un modèle entraîné sur un ensemble de test et calcule les métriques détaillées.

**Usage** :
```bash
python scripts/analysis/evaluate.py MODEL_FILE TEST_FILE [OPTIONS]
```

**Arguments** :
- `MODEL_FILE` (positionnel) - Fichier `.nn` du modèle à évaluer
- `TEST_FILE` (positionnel) - Fichier de données de test
- `--batch-size` (int, défaut: 100) - Taille de batch pour l'évaluation
- `--verbose` (flag) - Mode verbeux (affiche la progression)
- `--confusion-matrix` (flag) - Affiche la matrice de confusion

**Outputs** :
- Accuracy globale (%)
- Accuracy par classe avec nombre d'échantillons
- Matrice de confusion (si `--confusion-matrix`)

**Exemples** :

```bash
# Évaluation basique
python scripts/analysis/evaluate.py my_torch_network.nn dataset/dataset_test.txt

# Avec matrice de confusion
python scripts/analysis/evaluate.py my_torch_network.nn dataset/dataset_test.txt --confusion-matrix

# Mode verbeux pour voir la progression
python scripts/analysis/evaluate.py my_torch_network.nn dataset/dataset_test.txt --verbose

# Evaluation complète
python scripts/analysis/evaluate.py \
  ChessNetMedium_ep20_loss0.2656_valacc0.8950.nn \
  dataset/dataset_test.txt \
  --batch-size 64 \
  --confusion-matrix \
  --verbose
```

**Exemple de sortie** :
```
Model: ChessNetMedium_ep20_loss0.2656_valacc0.8950.nn
Test set: dataset/dataset_test.txt

Overall Accuracy: 89.50%

Per-class Accuracy:
  Class 0 (Nothing):   87.23% (48,502/55,612 samples)
  Class 1 (Check):     91.45% (45,678/49,960 samples)
  Class 2 (Checkmate): 90.12% (35,123/38,972 samples)

Confusion Matrix:
              Predicted
           0      1      2
Actual 0  48502  4210   2900
       1   3120  45678  1162
       2   2540   1309  35123
```

---

### 5. analysis/benchmark.py

**But** : Compare plusieurs runs d'entraînement et génère des visualisations.

**Usage** :
```bash
python scripts/analysis/benchmark.py [LOGS] [OPTIONS]
```

**Arguments** :
- `LOGS` (positionnels, optionnels) - Fichiers logs JSON spécifiques à comparer
- `--log-dir` (str, défaut: `logs`) - Dossier contenant les logs
- `--model` (str, optionnel) - Filtrer par type de modèle (`little`, `medium`, `large`, `pro`)
- `--metric` (str, défaut: `val_acc`) - Métrique à tracer
  - `train_loss` - Loss d'entraînement
  - `train_acc` - Accuracy d'entraînement
  - `val_loss` - Loss de validation
  - `val_acc` - Accuracy de validation
- `--dashboard` (flag) - Créer un dashboard complet 2x2 (toutes les métriques)
- `--save` (str, optionnel) - Dossier pour sauvegarder les graphiques
- `--no-plot` (flag) - Affiche seulement le tableau sans graphiques

**Outputs** :
- Tableau comparatif des runs
- Graphiques de courbes d'entraînement (si matplotlib installé)
- Analyse du meilleur modèle

**Exemples** :

```bash
# Comparer tous les logs disponibles
python scripts/analysis/benchmark.py

# Comparer des logs spécifiques
python scripts/analysis/benchmark.py logs/medium_adam_*.json

# Filtrer par type de modèle
python scripts/analysis/benchmark.py --model medium

# Créer un dashboard complet avec toutes les métriques
python scripts/analysis/benchmark.py --dashboard --save benchmarks

# Tracer une métrique spécifique
python scripts/analysis/benchmark.py --metric train_acc --save benchmarks

# Tableau seul (sans graphiques)
python scripts/analysis/benchmark.py --no-plot
```

**Exemple de sortie** :
```
=== Training Runs Comparison ===

Run Name              Model    Epochs  Best Val Acc  Final Train Acc  Time (min)
--------------------------------------------------------------------------------
medium_adam_lr0.001   medium   50      89.50%        95.20%           26.3
little_adam_lr0.001   little   50      85.12%        91.45%           12.1
large_adam_lr0.001    large    50      91.23%        96.78%           48.7

Best Model: large_adam_lr0.001 (91.23% val acc)

Graphs saved to: benchmarks/
  - val_acc_comparison.png
  - training_dashboard.png
```

---

## 🎯 Workflows Complets

### Workflow 1: Entraînement Simple

Pipeline basique pour entraîner et évaluer un modèle.

```bash
# 1. Préparer le dataset
python scripts/dataset/prepare_dataset.py

# 2. Entraîner un modèle medium
python scripts/training/train.py --model medium --epochs 50

# 3. Évaluer le modèle
python scripts/analysis/evaluate.py \
  ChessNetMedium_ep50_*.nn \
  dataset/dataset_test.txt \
  --confusion-matrix
```

---

### Workflow 2: Entraînement Avec Augmentation

Pipeline avec augmentation de données pour améliorer les performances.

```bash
# 1. Préparer le dataset
python scripts/dataset/prepare_dataset.py

# 2. Augmenter les données (x3)
python scripts/dataset/augment_dataset.py dataset/dataset_train.txt --factor 3

# 3. Entraîner avec données augmentées
python scripts/training/train.py \
  --model large \
  --augment 3 \
  --epochs 100 \
  --batch-size 128

# 4. Évaluer avec analyse détaillée
python scripts/analysis/evaluate.py \
  ChessNetLarge_*.nn \
  dataset/dataset_test.txt \
  --confusion-matrix \
  --verbose
```

---

### Workflow 3: Comparaison de Modèles

Pipeline pour entraîner plusieurs modèles et les comparer.

```bash
# 1. Préparer le dataset
python scripts/dataset/prepare_dataset.py

# 2. Entraîner plusieurs architectures
python scripts/training/train.py --model little --epochs 50 --name "little_baseline"
python scripts/training/train.py --model medium --epochs 50 --name "medium_baseline"
python scripts/training/train.py --model large --epochs 50 --name "large_baseline"

# 3. Comparer les résultats
python scripts/analysis/benchmark.py --dashboard --save benchmarks

# 4. Évaluer le meilleur modèle
python scripts/analysis/evaluate.py \
  ChessNetLarge_*.nn \
  dataset/dataset_test.txt \
  --confusion-matrix
```

---

### Workflow 4: Fine-tuning d'un Modèle

Pipeline pour affiner un modèle pré-entraîné.

```bash
# 1. Continuer l'entraînement d'un modèle existant
python scripts/training/train.py \
  --model medium \
  --load my_torch_network.nn \
  --epochs 20 \
  --lr 0.0001 \
  --save-name my_torch_network_finetuned.nn

# 2. Évaluer l'amélioration
python scripts/analysis/evaluate.py \
  my_torch_network_finetuned.nn \
  dataset/dataset_test.txt \
  --confusion-matrix
```

---

## 📊 Conseils & Best Practices

### Choix du Modèle

- **little** : Prototypage rapide, tests
- **medium** : Bon compromis performance/vitesse (recommandé)
- **large** : Meilleure accuracy, plus lent
- **pro** : Maximum de capacité, pour datasets très larges

### Hyperparamètres

**Learning Rate** :
- Adam : 0.001 (défaut) ou 0.0005 pour modèles larges
- SGD : 0.01 avec momentum=0.9

**Batch Size** :
- 64 : Bon défaut
- 128 : Pour modèles larges et GPUs
- 32 : Si mémoire limitée

**Epochs** :
- 50 : Bon point de départ
- 100+ : Pour convergence complète
- Early stopping : Surveillez val_acc

### Data Augmentation

- **Factor 1** : Pas d'augmentation (baseline)
- **Factor 2** : Recommandé pour la plupart des cas
- **Factor 3-4** : Pour datasets petits (<100k samples)

---

## 🐛 Troubleshooting

### Erreur: "File not found"
- Vérifiez que `prepare_dataset.py` a été exécuté
- Vérifiez les chemins relatifs depuis la racine du projet

### Mémoire insuffisante
- Réduisez `--batch-size` (64 → 32)
- Utilisez un modèle plus petit (`large` → `medium`)
- Activez subsampling dans train.py (déjà actif pour >100k samples)

### Accuracy faible (<70%)
- Augmentez le nombre d'epochs (50 → 100)
- Utilisez data augmentation (`--augment 2`)
- Essayez un modèle plus grand (`medium` → `large`)

### Overfitting (train_acc >> val_acc)
- Augmentez dropout (modifiez chess_net.py)
- Utilisez data augmentation
- Réduisez la complexité du modèle

---

## 📚 Voir Aussi

- [my_torch/README.md](../my_torch/README.md) - Documentation de l'API
- [examples/README.md](../examples/README.md) - Notebooks et demos
- [README.md](../README.md) - Documentation principale

---

**Dernière mise à jour** : 2025-12-20
