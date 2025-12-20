# MY_TORCH - TODO & Roadmap

Plan des prochaines étapes pour améliorer et compléter la librairie.

**Note** : Ce fichier sert de guide pour itérer étape par étape. Chaque section peut être implémentée indépendamment.

---

## 🎯 PRIORITÉ 1 - Tests Complets

### 1.1 Tests de Conformité (vs PyTorch)

**Fichier à créer** : `test/test_conformity.py`

**Objectif** : Valider que my_torch produit les mêmes résultats que PyTorch pour garantir la correctness.

**Installation requise** :
```bash
pip install torch
```

**Tests à implémenter** :

```python
import unittest
import numpy as np
import torch
from my_torch.nn import Linear, ReLU, Sigmoid
from my_torch.nn import CrossEntropyLoss, MSELoss
from my_torch.optim import Adam, SGD
from my_torch.tensor import Tensor

class TestLinearConformity(unittest.TestCase):
    def test_forward(self):
        """Compare Linear forward pass avec torch.nn.Linear"""
        # Setup identique (mêmes poids, même input)
        np.random.seed(42)
        torch.manual_seed(42)

        # My_torch
        my_linear = Linear(10, 5, init='normal')
        my_input = Tensor(np.random.randn(3, 10).astype(np.float32))
        my_output = my_linear.forward(my_input)

        # PyTorch (copier les mêmes poids)
        torch_linear = torch.nn.Linear(10, 5)
        # ... copier weights de my_linear vers torch_linear ...
        torch_output = torch_linear(torch.tensor(my_input.data))

        # Compare
        np.testing.assert_allclose(
            my_output.data,
            torch_output.detach().numpy(),
            rtol=1e-5,
            atol=1e-6
        )

class TestActivationsConformity(unittest.TestCase):
    def test_relu_forward(self):
        """Compare ReLU avec torch.nn.ReLU"""
        pass

    def test_sigmoid_forward(self):
        """Compare Sigmoid avec torch.nn.Sigmoid"""
        pass

    def test_relu_backward(self):
        """Compare ReLU backward avec torch"""
        pass

class TestLossConformity(unittest.TestCase):
    def test_crossentropy(self):
        """Compare CrossEntropyLoss avec torch.nn.CrossEntropyLoss"""
        pass

    def test_mse(self):
        """Compare MSELoss avec torch.nn.MSELoss"""
        pass

class TestOptimizerConformity(unittest.TestCase):
    def test_adam_step(self):
        """Compare Adam update avec torch.optim.Adam"""
        pass

    def test_sgd_momentum(self):
        """Compare SGD+momentum avec torch.optim.SGD"""
        pass
```

**Méthode** :
1. Créer input et weights identiques (même seed)
2. Forward pass my_torch vs PyTorch
3. Backward pass et gradients
4. Comparer avec `np.testing.assert_allclose(atol=1e-6, rtol=1e-5)`

**Critère de réussite** : Tous les tests passent avec tolerance < 1e-5

---

### 1.2 Tests Unitaires (Coverage 80%+)

**Fichiers existants à compléter** :

#### test/test_activations.py
```python
# À ajouter:
- test_relu_with_negative_values()
- test_relu_with_zero()
- test_relu_edge_cases() # très grands/petits nombres
- test_leakyrelu_forward()
- test_leakyrelu_backward()
- test_sigmoid_forward()
- test_sigmoid_backward()
- test_sigmoid_edge_cases() # overflow/underflow
- test_softmax_forward()
- test_softmax_backward()
- test_softmax_sum_to_one()
```

#### test/test_loss.py
```python
# À ajouter:
- test_mse_forward()
- test_mse_backward()
- test_mse_with_different_shapes()
- test_crossentropy_forward()
- test_crossentropy_backward()
- test_crossentropy_with_from_logits()
- test_crossentropy_with_onehot()
- test_crossentropy_edge_cases()
```

#### test/test_optimizers.py
```python
# À ajouter:
- test_sgd_step()
- test_sgd_with_momentum()
- test_sgd_with_weight_decay()
- test_adam_step()
- test_adam_with_weight_decay()
- test_adam_state_persistence()
```

**Nouveaux fichiers à créer** :

#### test/test_dropout.py
```python
class TestDropout(unittest.TestCase):
    def test_forward_train_mode(self):
        """Dropout désactive p% des neurones"""

    def test_forward_eval_mode(self):
        """Eval mode: passe-tout (pas de dropout)"""

    def test_backward(self):
        """Gradient propagation à travers dropout"""

    def test_scaling(self):
        """Vérifier le scaling factor (1-p)"""
```

#### test/test_sequential.py
```python
class TestSequential(unittest.TestCase):
    def test_forward_single_layer(self):
    def test_forward_multiple_layers(self):
    def test_backward(self):
    def test_add_layer(self):
    def test_parameters():
```

#### test/test_module.py
```python
class TestModule(unittest.TestCase):
    def test_train_mode(self):
    def test_eval_mode(self):
    def test_parameters_iterator(self):
    def test_zero_grad(self):
```

#### test/test_data_augmentation.py
```python
class TestDataAugmentation(unittest.TestCase):
    def test_flip_horizontal(self):
        """Vérifier symétrie correcte"""

    def test_rotate_180(self):
        """Rotation + swap couleurs"""

    def test_add_noise(self):
        """Bruit gaussien appliqué correctement"""

    def test_augment_batch(self):
        """Batch augmentation avec factor"""
```

#### test/test_fen_parser.py
```python
class TestFENParser(unittest.TestCase):
    def test_initial_position(self):
        """Position initiale d'échecs"""

    def test_empty_board(self):
    def test_complex_position(self):
    def test_tensor_shape(self):
        """Vérifie shape (768,)"""

    def test_one_hot_encoding(self):
        """Vérifie encoding correct des pièces"""
```

#### test/test_dataset.py
```python
class TestDataset(unittest.TestCase):
    def test_load_dataset(self):
    def test_label_mapping(self):
    def test_dataset_shapes(self):
```

#### test/test_save_load.py
```python
class TestSaveLoad(unittest.TestCase):
    def test_save_model(self):
    def test_load_model(self):
    def test_save_load_roundtrip(self):
        """Save puis load, vérifier identique"""
```

#### test/test_logger.py
```python
class TestTrainingLogger(unittest.TestCase):
    def test_log_epoch(self):
    def test_save_to_json(self):
    def test_print_summary(self):
```

**Lancer les tests avec coverage** :
```bash
pip install coverage
coverage run -m unittest discover test
coverage report
coverage html  # Génère rapport HTML
```

**Objectif** : 80%+ code coverage

---

### 1.3 Tests d'Intégration (End-to-End)

**Fichier** : `test/test_integration.py`

**Objectif** : Tester le workflow complet

**Données de test** : Créer `test/fixtures/mini_dataset.txt` (100 positions)

```python
class TestTrainingPipeline(unittest.TestCase):
    def test_complete_training_pipeline(self):
        """Test: load data → train → save → load → predict"""
        # 1. Charger mini dataset
        X_train, y_train = load_dataset('test/fixtures/mini_dataset.txt')

        # 2. Créer modèle simple
        model = ChessNetSimple(768)

        # 3. Entraîner 5 epochs
        optimizer = Adam(model.parameters(), lr=0.001)
        loss_fn = CrossEntropyLoss()
        # ... training loop ...

        # 4. Sauvegarder
        save_model(model, 'test/fixtures/test_model.nn')

        # 5. Charger le modèle sauvegardé
        state = load_model('test/fixtures/test_model.nn')

        # 6. Vérifier que prédictions sont identiques
        # ... predictions ...

class TestAugmentationPipeline(unittest.TestCase):
    def test_load_augment_train(self):
        """Test: load → augment → train"""
        pass

class TestEvaluationPipeline(unittest.TestCase):
    def test_load_model_evaluate_metrics(self):
        """Test: load model → evaluate → metrics"""
        pass
```

---

### 1.4 README Tests

**Fichier** : `test/README.md`

```markdown
# Tests - Guide

## Organisation

test/
├── test_conformity.py       # Conformité PyTorch (TODO)
├── test_activations.py       # Tests activations (EN COURS)
├── test_loss.py              # Tests loss functions (EN COURS)
├── test_optimizers.py        # Tests optimizers (EN COURS)
├── test_dropout.py           # Tests dropout (TODO)
├── test_sequential.py        # Tests sequential (TODO)
├── test_module.py            # Tests module base (TODO)
├── test_data_augmentation.py # Tests augmentation (TODO)
├── test_fen_parser.py        # Tests FEN parser (TODO)
├── test_dataset.py           # Tests dataset (TODO)
├── test_save_load.py         # Tests save/load (TODO)
├── test_logger.py            # Tests logger (TODO)
├── test_integration.py       # Tests E2E (TODO)
└── fixtures/                 # Données de test
    └── mini_dataset.txt

## Lancer les Tests

### Tous les tests
```bash
make test
```

### Test spécifique
```bash
python test/test_activations.py
```

### Avec coverage
```bash
pip install coverage
coverage run -m unittest discover test
coverage report
coverage html  # Rapport HTML dans htmlcov/
```

## Conformité PyTorch

Les tests de conformité nécessitent PyTorch :
```bash
pip install torch
python test/test_conformity.py
```

## Checklist

- [ ] test_conformity.py (PyTorch)
- [ ] Compléter test_activations.py
- [ ] Compléter test_loss.py
- [ ] Compléter test_optimizers.py
- [ ] Créer test_dropout.py
- [ ] Créer test_sequential.py
- [ ] Créer test_module.py
- [ ] Créer test_data_augmentation.py
- [ ] Créer test_fen_parser.py
- [ ] Créer test_dataset.py
- [ ] Créer test_save_load.py
- [ ] Créer test_logger.py
- [ ] Créer test_integration.py
- [ ] 80%+ coverage
- [ ] CI/CD (GitHub Actions)
```

---

## 🎯 PRIORITÉ 2 - Hyperparameter Optimization

### 2.1 Ray Tune Integration

**Fichier** : `scripts/training/hyperparam_search_raytune.py`

**Objectif** : Recherche automatique d'hyperparamètres avec Ray Tune

**Installation** :
```bash
pip install "ray[tune]"
```

**Implémentation** :

```python
#!/usr/bin/env python3
"""
Hyperparameter search avec Ray Tune

Usage:
    python scripts/training/hyperparam_search_raytune.py --trials 20 --max-epochs 50
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from ray import tune
from ray.tune.schedulers import ASHAScheduler
from my_torch.models import ChessNetMedium
from my_torch.optim import Adam
from my_torch.nn import CrossEntropyLoss
from my_torch.utils.dataset import load_dataset

def train_chess_net(config):
    """Training function for Ray Tune"""
    # Charger data
    X_train, y_train = load_dataset('dataset/dataset_train.txt')
    X_val, y_val = load_dataset('dataset/dataset_test.txt')

    # Créer modèle
    model = ChessNetMedium(768)

    # Optimizer avec config de Ray Tune
    optimizer = Adam(model.parameters(), lr=config["lr"])

    # Train pour config["epochs"] epochs
    # ... training loop ...

    # Return final validation accuracy
    return {"val_acc": final_val_acc}

# Search space
config = {
    "lr": tune.loguniform(1e-4, 1e-2),
    "batch_size": tune.choice([32, 64, 128, 256]),
    "dropout": tune.uniform(0.2, 0.5),
    "optimizer": tune.choice(["adam", "sgd"]),
    "hidden_size": tune.choice([256, 512, 1024]),
}

# Scheduler (early stopping)
scheduler = ASHAScheduler(
    metric="val_acc",
    mode="max",
    max_t=50,  # Max epochs
    grace_period=10,
    reduction_factor=2
)

# Run search
analysis = tune.run(
    train_chess_net,
    config=config,
    num_samples=20,  # 20 trials
    scheduler=scheduler,
    resources_per_trial={"cpu": 2}
)

# Best config
best_config = analysis.best_config
print(f"Best config: {best_config}")
print(f"Best val_acc: {analysis.best_result['val_acc']}")

# Save results
analysis.results_df.to_csv("ray_tune_results.csv")
```

**Output** : `ray_results/` avec logs de tous les trials

---

### 2.2 Optuna Integration

**Fichier** : `scripts/training/hyperparam_search_optuna.py`

**Objectif** : Alternative à Ray Tune (plus simple, meilleures visualisations)

**Installation** :
```bash
pip install optuna
```

**Implémentation** :

```python
#!/usr/bin/env python3
"""
Hyperparameter search avec Optuna

Usage:
    python scripts/training/hyperparam_search_optuna.py --trials 50
"""

import optuna
from my_torch.models import ChessNetMedium
from my_torch.optim import Adam
from my_torch.nn import CrossEntropyLoss
from my_torch.utils.dataset import load_dataset

def objective(trial):
    """Optuna objective function"""
    # Suggest hyperparameters
    lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    dropout = trial.suggest_uniform("dropout", 0.2, 0.5)

    # Créer et entraîner modèle
    model = ChessNetMedium(768)
    optimizer = Adam(model.parameters(), lr=lr)

    # Train and return validation accuracy
    val_acc = train_and_evaluate(model, optimizer, batch_size, dropout)

    return val_acc

# Create study
study = optuna.create_study(
    direction="maximize",
    study_name="chess_net_optimization"
)

# Optimize
study.optimize(objective, n_trials=50)

# Best params
print(f"Best params: {study.best_params}")
print(f"Best val_acc: {study.best_value}")

# Visualization
import optuna.visualization as vis
vis.plot_optimization_history(study).show()
vis.plot_param_importances(study).show()
vis.plot_parallel_coordinate(study).show()
```

**Output** :
- SQLite database (`optuna.db`)
- Visualisations HTML

---

### 2.3 Format Turtle pour Sauvegarde

**Fichier** : `my_torch/utils/save_load_turtle.py`

**Objectif** : Sauvegarder modèles au format Turtle (RDF) comme demandé par l'évaluateur

**Installation** :
```bash
pip install rdflib
```

**Recherche à faire** :
1. Comprendre le format Turtle/RDF
2. Structurer les poids de réseau de neurones en triplets RDF
3. Encoder efficacement les arrays NumPy (base64?)

**Structure RDF proposée** :

```turtle
@prefix nn: <http://my_torch.org/nn#> .
@prefix model: <http://my_torch.org/model#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

model:ChessNetMedium a nn:NeuralNetwork ;
    nn:architecture "ChessNetMedium" ;
    nn:version "1.0" ;
    nn:inputSize 768 ;
    nn:outputSize 3 ;
    nn:hasLayer model:fc1, model:fc2, model:fc3, model:output .

model:fc1 a nn:LinearLayer ;
    nn:layerName "fc1" ;
    nn:inputSize 768 ;
    nn:outputSize 512 ;
    nn:initialization "he" ;
    nn:weightsBase64 "..." ;  # Encoder poids en base64
    nn:biasBase64 "..." .

model:dropout1 a nn:DropoutLayer ;
    nn:layerName "dropout1" ;
    nn:dropoutRate 0.3 .

# ... autres couches ...
```

**Implémentation** :

```python
from rdflib import Graph, Namespace, Literal, URIRef, BNode
from rdflib.namespace import RDF, XSD
import base64
import numpy as np

# Namespaces
NN = Namespace("http://my_torch.org/nn#")
MODEL = Namespace("http://my_torch.org/model#")

def save_model_turtle(model, filepath):
    """Save model to Turtle format (.ttl)"""
    g = Graph()
    g.bind("nn", NN)
    g.bind("model", MODEL)

    # Add model metadata
    model_uri = MODEL.ChessNetMedium
    g.add((model_uri, RDF.type, NN.NeuralNetwork))
    g.add((model_uri, NN.architecture, Literal("ChessNetMedium")))
    g.add((model_uri, NN.inputSize, Literal(768, datatype=XSD.integer)))
    g.add((model_uri, NN.outputSize, Literal(3, datatype=XSD.integer)))

    # Add layers
    for name, module in model._modules.items():
        layer_uri = MODEL[name]

        if hasattr(module, 'weight'):  # Linear layer
            g.add((layer_uri, RDF.type, NN.LinearLayer))

            # Encode weights to base64
            weights_bytes = module.weight.data.tobytes()
            weights_b64 = base64.b64encode(weights_bytes).decode('utf-8')
            g.add((layer_uri, NN.weightsBase64, Literal(weights_b64)))

            # Shape metadata
            g.add((layer_uri, NN.weightShape, Literal(str(module.weight.shape))))

            # Bias
            if module.bias is not None:
                bias_bytes = module.bias.data.tobytes()
                bias_b64 = base64.b64encode(bias_bytes).decode('utf-8')
                g.add((layer_uri, NN.biasBase64, Literal(bias_b64)))

        # Add to hasLayer
        g.add((model_uri, NN.hasLayer, layer_uri))

    # Serialize to Turtle
    g.serialize(destination=filepath, format='turtle')

def load_model_turtle(filepath):
    """Load model from Turtle format"""
    g = Graph()
    g.parse(filepath, format='turtle')

    # Parse RDF and reconstruct model
    # Query for layers
    query = """
    SELECT ?layer ?type WHERE {
        ?model nn:hasLayer ?layer .
        ?layer rdf:type ?type .
    }
    """

    state = {}
    for row in g.query(query):
        layer_name = str(row.layer).split('#')[-1]
        # Decode base64 weights
        # Reconstruct arrays
        # Add to state dict

    return state
```

**Notes** :
- Format inhabituel pour ML mais demandé par l'évaluateur
- Avantages : Standard sémantique, interopérable, human-readable
- Inconvénients : Verbeux, pas optimisé pour NumPy arrays
- Alternative possible : HDF5 (`.h5`) plus adapté pour ML

**À creuser** :
1. Pourquoi Turtle ? (demande spécifique évaluateur)
2. Comment encoder efficacement des arrays NumPy volumineux ?
3. Existe-t-il des exemples de libs ML qui utilisent RDF/Turtle ?

---

## 🎯 PRIORITÉ 3 - Améliorations Librairie (Optionnel)

### 3.1 Batch Normalization

**Fichier** : `my_torch/nn/batchnorm.py`

**Référence** : https://arxiv.org/abs/1502.03167

```python
class BatchNorm1d(Module):
    """Batch Normalization pour couches FC"""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Paramètres trainables
        self.gamma = Tensor.ones(num_features)  # Scale
        self.beta = Tensor.zeros(num_features)  # Shift

        # Running stats (pour eval)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, input):
        if self.training:
            # Training: normalize batch
            mean = input.mean(axis=0)
            var = input.var(axis=0)

            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var

            # Normalize
            x_norm = (input - mean) / np.sqrt(var + self.eps)
        else:
            # Eval: use running stats
            x_norm = (input - self.running_mean) / np.sqrt(self.running_var + self.eps)

        # Scale and shift
        return self.gamma * x_norm + self.beta

    def backward(self, grad_output):
        # ... backward pass ...
        pass
```

---

### 3.2 Learning Rate Scheduling

**Fichier** : `my_torch/optim/scheduler.py`

```python
class StepLR:
    """Decay LR by gamma every step_size epochs"""

    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.epoch = 0

    def step(self):
        self.epoch += 1
        if self.epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma

class ExponentialLR:
    """Exponential decay: lr = lr * gamma^epoch"""

    def __init__(self, optimizer, gamma):
        self.optimizer = optimizer
        self.gamma = gamma
        self.epoch = 0

    def step(self):
        self.optimizer.lr *= self.gamma
        self.epoch += 1

class ReduceLROnPlateau:
    """Reduce LR when metric plateaus"""

    def __init__(self, optimizer, mode='min', factor=0.1, patience=10):
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.best = None
        self.num_bad_epochs = 0

    def step(self, metric):
        if self.best is None:
            self.best = metric
        elif self._is_better(metric):
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs >= self.patience:
                self.optimizer.lr *= self.factor
                self.num_bad_epochs = 0
```

---

### 3.3 Gradient Clipping

**Fichier** : `my_torch/nn/utils.py`

```python
def clip_grad_norm_(parameters, max_norm):
    """Clip gradients by norm"""
    total_norm = 0
    for p in parameters:
        if p.grad is not None:
            param_norm = np.linalg.norm(p.grad.data)
            total_norm += param_norm ** 2
    total_norm = np.sqrt(total_norm)

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            if p.grad is not None:
                p.grad.data *= clip_coef

def clip_grad_value_(parameters, clip_value):
    """Clip gradients by value"""
    for p in parameters:
        if p.grad is not None:
            p.grad.data = np.clip(p.grad.data, -clip_value, clip_value)
```

---

### 3.4 Plus d'Optimiseurs

**RMSprop** - `my_torch/optim/rmsprop.py` :
```python
class RMSprop(Optimizer):
    def __init__(self, parameters, lr=0.01, alpha=0.99, eps=1e-8):
        # v = alpha * v + (1 - alpha) * grad^2
        # w = w - lr * grad / (sqrt(v) + eps)
        pass
```

**AdaGrad** - `my_torch/optim/adagrad.py` :
```python
class AdaGrad(Optimizer):
    def __init__(self, parameters, lr=0.01, eps=1e-10):
        # v = v + grad^2
        # w = w - lr * grad / (sqrt(v) + eps)
        pass
```

---

## 📋 Checklist Globale

### Phase Actuelle (Documentation) ✅
- [x] README.md principal (racine)
- [x] scripts/README.md
- [x] my_torch/README.md
- [x] examples/README.md (update)
- [x] Makefile (fix fclean)
- [x] train.py (--save-name)
- [x] TODO.md (ce fichier)

### Phase Tests (Prochaine)
- [ ] test/test_conformity.py (PyTorch)
- [ ] Compléter tests unitaires (80% coverage)
- [ ] test/test_integration.py (E2E)
- [ ] test/README.md
- [ ] Fixtures de test (mini_dataset.txt)
- [ ] CI/CD setup (GitHub Actions)

### Phase Optimisation
- [ ] Ray Tune integration
- [ ] Optuna integration
- [ ] Format Turtle (recherche + implémentation)
- [ ] Comparer résultats hyperparameter search

### Phase Améliorations Lib (Optionnel)
- [ ] Batch Normalization
- [ ] Learning Rate Scheduling
- [ ] Gradient Clipping
- [ ] RMSprop/AdaGrad optimizers

---

## 🔍 Notes & Recherches

### Format Turtle/RDF

**Questions à explorer** :
1. **Pourquoi Turtle ?** - Demande spécifique de l'évaluateur, à clarifier
2. **Encoding des arrays** - Base64 semble le plus simple
3. **Performance** - RDF est verbeux, peut être lent pour gros modèles
4. **Alternative HDF5** - `.h5` est standard pour ML, plus efficace

**Ressources** :
- RDFLib : https://rdflib.readthedocs.io/
- Turtle spec : https://www.w3.org/TR/turtle/
- RDF for ML : (à rechercher)

### Ray Tune vs Optuna

**Ray Tune** :
- ✅ Plus puissant (distributed, schedulers avancés)
- ✅ Meilleur pour large-scale search
- ✅ Intégration TensorBoard
- ❌ Plus complexe à setup

**Optuna** :
- ✅ Plus simple à utiliser
- ✅ Meilleures visualisations out-of-the-box
- ✅ Pruning automatique efficace
- ✅ Interface web (optuna-dashboard)
- ❌ Moins adapté pour distributed

**Recommandation** : Implémenter les deux, comparer sur cas d'usage

---

## 📚 Ressources

### Tests
- PyTorch testing : https://pytorch.org/docs/stable/testing.html
- Python unittest : https://docs.python.org/3/library/unittest.html
- Coverage.py : https://coverage.readthedocs.io/

### Hyperparameter Search
- Ray Tune : https://docs.ray.io/en/latest/tune/index.html
- Optuna : https://optuna.readthedocs.io/
- Optuna + Ray : https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ray.html

### Turtle/RDF
- RDFLib : https://rdflib.readthedocs.io/
- Turtle spec : https://www.w3.org/TR/turtle/
- SPARQL queries : https://www.w3.org/TR/sparql11-query/

### Batch Norm & Optimizations
- Batch Norm paper : https://arxiv.org/abs/1502.03167
- PyTorch impl : https://github.com/pytorch/pytorch/blob/master/torch/nn/modules/batchnorm.py
- Gradient clipping : https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html

---

## 🎯 Prochaine Étape Recommandée

1. **Commencer par les tests de conformité** (test_conformity.py)
   - Valide la correctness de l'implémentation
   - Détecte les bugs rapidement
   - Donne confiance dans le code

2. **Compléter les tests unitaires**
   - Améliore la robustesse
   - Facilite les futures modifications
   - Atteindre 80%+ coverage

3. **Implémenter Optuna** (plus simple que Ray Tune)
   - Trouver les meilleurs hyperparamètres
   - Améliorer les performances
   - Visualiser l'impact des hyperparamètres

4. **Explorer le format Turtle**
   - Comprendre pourquoi c'est demandé
   - Implémenter save/load
   - Comparer avec format pickle actuel

---

**Dernière mise à jour** : 2025-12-20
**Prochaine étape** : Tests de conformité PyTorch
