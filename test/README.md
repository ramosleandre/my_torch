# Tests - Guide

## Organisation

```
test/
├── test_activations.py       # Tests fonctions d'activation
├── test_loss.py              # Tests fonctions de perte
├── test_optimizers.py        # Tests optimiseurs
├── test_dropout.py           # Tests couche dropout
├── test_sequential.py        # Tests conteneur sequential
├── test_module.py            # Tests classe Module
├── test_data_augmentation.py # Tests augmentation de donnees
├── test_fen_parser.py        # Tests parseur FEN
├── test_dataset.py           # Tests chargement dataset
├── test_save_load.py         # Tests sauvegarde/chargement
├── test_logger.py            # Tests logger
├── test_conformity.py        # Tests conformite PyTorch
├── test_integration.py       # Tests E2E
└── fixtures/
    └── mini_dataset.txt      # Donnees de test
```

## Lancer les Tests

### Tous les tests
```bash
python -m unittest discover test -v
```

### Test specifique
```bash
python -m unittest test.test_activations -v
```

### Avec coverage
```bash
pip install coverage
coverage run -m unittest discover test
coverage report
coverage html
```

## Tests de Conformite PyTorch

Necessitent PyTorch:
```bash
pip install torch
python -m unittest test.test_conformity -v
```
