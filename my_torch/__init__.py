"""
MY_TORCH - Neural Network Library
"""

# Import conditionnel pour éviter les erreurs si les classes n'existent pas encore
try:
    from .tensor import Tensor, zeros, ones, randn
except ImportError:
    Tensor = None

from . import nn
from . import optim
from . import utils
from . import models

__version__ = "1.0.0"
__all__ = ['Tensor', 'nn', 'optim', 'utils', 'models']
