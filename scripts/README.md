# Scripts

Training pipeline for the chess neural network.

## Workflow

```bash
# 1. Prepare dataset
python scripts/dataset/prepare.py

# 2. Augment (choose mode)
python scripts/dataset/augment.py --mode both  # x4

# 3. Search hyperparams (optional)
python scripts/training/search.py --arch large --trials 30

# 4. Train
python scripts/training/train.py --arch large --params params_large.json --epochs 30 --save model.nn

# 5. Compare
python scripts/benchmark/compare.py --plot
```

## Dataset

```bash
# Combine check/checkmate/nothing folders
python scripts/dataset/prepare.py

# Augment dataset
python scripts/dataset/augment.py --mode flip    # x2 (horizontal mirror)
python scripts/dataset/augment.py --mode invert  # x2 (180° + color swap)
python scripts/dataset/augment.py --mode both    # x4 (all combinations)
```

## Training

```bash
# Basic
python scripts/training/train.py --arch medium --epochs 30 --save model.nn

# With params from search
python scripts/training/train.py --arch medium --params params_medium.json --epochs 30 --save model.nn

# Resume training
python scripts/training/train.py --arch medium --resume model.nn --epochs 15 --save model.nn

# With visualization
python scripts/training/train.py --arch medium --epochs 30 --visualize --save model.nn
```

| Option | Description | Default |
|--------|-------------|---------|
| `--arch` | small, medium, large | small |
| `--epochs` | Training epochs | 10 |
| `--batch` | Batch size | 128 |
| `--lr` | Learning rate | 0.001 |
| `--clip-grad` | Gradient clipping | 1.0 |
| `--patience` | LR scheduler patience | 5 |
| `--params` | Load params JSON | - |
| `--resume` | Resume from model | - |
| `--save` | Output model path | - |
| `--visualize` | Live plots | false |

## Hyperparameter Search

```bash
pip install optuna "ray[tune]"
python scripts/training/search.py --arch large --trials 50 --epochs 10
```

## Benchmark

```bash
# Compare all models
python scripts/benchmark/compare.py --plot

# Visualize single log
python scripts/benchmark/visualize.py logs/large_*.json

# Predict
python scripts/benchmark/predict.py "FEN" --model model.nn --arch large
```

## Demo

```bash
python demo/server.py
# Open http://localhost:8080
```
