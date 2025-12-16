# -*- coding: utf-8 -*-
"""
Save and Load models
"""

import pickle
import json
import numpy as np


def save_model(model, filepath):
    """
    Save model to file

    Args:
        model: Model to save
        filepath: Path to save file
    """
    state = {
        'class_name': model.__class__.__name__,
        'parameters': {}
    }

    # Save all parameters
    for name, param in model._parameters.items():
        if param is not None:
            state['parameters'][name] = param.data

    # Save nested modules
    for name, module in model._modules.items():
        state[name] = _serialize_module(module)

    with open(filepath, 'wb') as f:
        pickle.dump(state, f)


def load_model(filepath):
    """
    Load model from file

    Args:
        filepath: Path to model file

    Returns:
        Loaded model
    """
    with open(filepath, 'rb') as f:
        state = pickle.load(f)

    return state


def _serialize_module(module):
    """Serialize a module recursively"""
    state = {
        'class_name': module.__class__.__name__,
        'parameters': {}
    }

    for name, param in module._parameters.items():
        if param is not None:
            state['parameters'][name] = param.data

    for name, submodule in module._modules.items():
        state[name] = _serialize_module(submodule)

    return state
