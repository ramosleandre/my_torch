#!/usr/bin/env python3
"""
Chess Neural Network Demo Server
Run: python demo/server.py
Open: http://localhost:8080
"""
import sys
import os
import json
from http.server import HTTPServer, SimpleHTTPRequestHandler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from my_torch.tensor import Tensor
from my_torch.utils.fen_parser import fen_to_tensor
from my_torch.utils.save_load import load_model
from my_torch.models.chess_net import FenSmall, FenMedium, FenLarge

MODELS = {"small": FenSmall, "medium": FenMedium, "large": FenLarge}
LABELS = ["Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"]

# Sample positions for demo
DEMO_POSITIONS = [
    # Checkmates
    {"fen": "rnb1kbnr/pppp1ppp/4p3/8/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "name": "Fool's Mate - Checkmate Black"},
    {"fen": "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4", "name": "Scholar's Mate - Checkmate White"},
    {"fen": "rnbqkbnr/ppppp2p/5p2/6pQ/4P3/3P4/PPP2PPP/RNB1KBNR b KQkq - 1 3", "name": "Checkmate White (#2)"},
    {"fen": "r1bqk2r/pppp1Qpp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 5", "name": "Checkmate White (#3)"},
    
    # Checks
    {"fen": "rnbqkbnr/ppp2ppp/3p4/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 3", "name": "Check White - Queen Attack"},
    {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 3 3", "name": "Check White - Threatening Mate"},
    {"fen": "rnbqk1nr/pppp1ppp/4p3/8/1b1PP3/8/PPP2PPP/RNBQKBNR w KQkq - 1 3", "name": "Check Black - Bishop Pin"},
    {"fen": "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2", "name": "Check White - Early Queen"},
    
    # Nothing/Normal
    {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "name": "Starting Position (Nothing)"},
    {"fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "name": "Italian Opening (Nothing)"},
]

# Load model
loaded_model = None
loaded_arch = None

def load_nn_model(arch="small"):
    global loaded_model, loaded_arch
    model_path = f"model_{arch}.nn"
    if not os.path.exists(model_path):
        return None
    
    loaded_model = MODELS[arch]()
    state = load_model(model_path)
    
    def load_weights(module, state):
        for name, param in state.get('parameters', {}).items():
            if name in module._parameters and param is not None:
                module._parameters[name].data = param
        for name, substate in state.items():
            if name not in ['class_name', 'parameters'] and isinstance(substate, dict):
                if name in module._modules:
                    load_weights(module._modules[name], substate)
    
    load_weights(loaded_model, state)
    loaded_model.eval()
    loaded_arch = arch
    return loaded_model

def predict(fen):
    if loaded_model is None:
        return None
    
    tensor = fen_to_tensor(fen).reshape(1, -1)
    pred = loaded_model.forward(Tensor(tensor))
    probs = pred.data[0].tolist()
    
    return {
        "prediction": LABELS[np.argmax(probs)],
        "probabilities": {label: round(prob, 4) for label, prob in zip(LABELS, probs)}
    }

class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.path.dirname(os.path.abspath(__file__)), **kwargs)
    
    def do_GET(self):
        if self.path == "/api/positions":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(DEMO_POSITIONS).encode())
        elif self.path.startswith("/api/predict"):
            from urllib.parse import urlparse, parse_qs
            query = parse_qs(urlparse(self.path).query)
            fen = query.get("fen", [""])[0]
            arch = query.get("arch", ["small"])[0]
            
            if loaded_arch != arch:
                load_nn_model(arch)
            
            result = predict(fen)
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
        elif self.path == "/api/models":
            models = []
            for arch in ["small", "medium", "large"]:
                path = f"model_{arch}.nn"
                if os.path.exists(path):
                    models.append(arch)
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(models).encode())
        else:
            super().do_GET()

def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("Loading default model...")
    load_nn_model("small")
    
    port = 8080
    server = HTTPServer(("", port), DemoHandler)
    print(f"\nDemo server running at http://localhost:{port}")
    print("Press Ctrl+C to stop\n")
    server.serve_forever()

if __name__ == "__main__":
    main()
