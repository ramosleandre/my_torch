#!/usr/bin/env python3
import sys
import os
import argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from my_torch.tensor import Tensor
from my_torch.utils.fen_parser import fen_to_tensor
from my_torch.utils.save_load import load_model
from my_torch.models.chess_net import FenSmall, FenMedium, FenLarge

MODELS = {"small": FenSmall, "medium": FenMedium, "large": FenLarge}
LABELS = ["Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fen")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arch", choices=["small", "medium", "large"], required=True)
    args = parser.parse_args()

    model = MODELS[args.arch]()
    state = load_model(args.model)
    
    for name, param in state.get('parameters', {}).items():
        if name in model._parameters:
            model._parameters[name].data = param
    
    model.eval()
    tensor = fen_to_tensor(args.fen).reshape(1, -1)
    pred = model.forward(Tensor(tensor))
    probs = pred.data[0]
    
    print(f"FEN: {args.fen}")
    print(f"Prediction: {LABELS[np.argmax(probs)]}")
    for i, (label, prob) in enumerate(zip(LABELS, probs)):
        print(f"  {label}: {prob:.4f}")

if __name__ == "__main__":
    main()
