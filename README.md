# MY_TORCH - Neural Network Library

Implementation complete d'une librairie de reseaux de neurones from scratch pour l'analyse de positions d'echecs.

## Structure du projet

```
my_torch/
  tensor.py              Classe Tensor avec gradient
  nn/
    module.py            Classe de base
    linear.py            Couche fully connected
    sequential.py        Container
    dropout.py           Regularisation
    activation/          ReLU, LeakyReLU, Sigmoid, Softmax
    loss/                MSE, CrossEntropy
  optim/
    optimizer.py         Classe de base
    sdg.py              SGD
    adam.py             Adam
  utils/
    save_load.py        Save/Load
    fen_parser.py       FEN to tensor
    dataset.py          Dataset loader
  models/
    chess_net.py        Chess architectures
```

## Utilisation

### Mode prediction
```bash
./my_torch_analyzer --predict my_torch_network.nn positions.txt
```

### Mode training
```bash
./my_torch_analyzer --train my_torch_network.nn dataset.txt
./my_torch_analyzer --train --save new_model.nn my_torch_network.nn dataset.txt
```

## Reproduction

### 1. Preparer le dataset
```bash
python3 prepare_dataset.py
```

Format attendu dans dataset/:
```
checkmate/
  10_pieces.txt
  20_pieces.txt
  many_pieces.txt
check/
  10_pieces.txt
  20_pieces.txt
  many_pieces.txt
nothing/
  10_pieces.txt
  20_pieces.txt
  many_pieces.txt
```

### 2. Entrainer un nouveau modele
```bash
python3 train_real.py
```

Le script entraine sur 100k positions pendant 40 epochs.
Accuracy attendue: 60-65%

### 3. Tester
```bash
./my_torch_analyzer --predict my_torch_network.nn dataset_test.txt
```

## Format des donnees

### Fichier d'entree (FEN + label)
```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing
8/8/8/1p1p2p1/q1p5/8/K1k5/8 w - - 4 70 Checkmate Black
```

### Sortie attendue
```
Nothing
Check
Checkmate
```

## Modeles fournis

- my_torch_network.nn : 3 classes (Checkmate/Check/Nothing)
- my_torch_network_simple.nn : 2 classes (Check/Nothing)
- my_torch_network_full.nn : 5 classes (avec couleurs)

## Dependencies

- Python 3.x
- numpy
