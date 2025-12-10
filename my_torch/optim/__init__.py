"""
Optimizers
"""

__all__ = []

try:
    from .optimizer import Optimizer
    __all__.append('Optimizer')
except (ImportError, AttributeError):
    Optimizer = None

try:
    from .sdg import SGD
    __all__.append('SGD')
except (ImportError, AttributeError):
    SGD = None

try:
    from .adam import Adam
    __all__.append('Adam')
except (ImportError, AttributeError):
    Adam = None
