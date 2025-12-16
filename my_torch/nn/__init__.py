"""
Neural Network Module
"""

# Import conditionnel - les classes seront disponibles quand elles seront codées
# Pour l'instant, on importe juste ce qui existe

__all__ = []

# Module (base class)
try:
    from .module import Module
    __all__.append('Module')
except (ImportError, AttributeError):
    Module = None

# Linear layer
try:
    from .linear import Linear
    __all__.append('Linear')
except (ImportError, AttributeError):
    Linear = None

# Sequential
try:
    from .sequential import Sequential
    __all__.append('Sequential')
except (ImportError, AttributeError):
    Sequential = None

# Activations
try:
    from .activation.relu import ReLU
    __all__.append('ReLU')
except (ImportError, AttributeError):
    ReLU = None

try:
    from .activation.leakyrelu import LeakyReLU
    __all__.append('LeakyReLU')
except (ImportError, AttributeError):
    LeakyReLU = None

try:
    from .activation.sigmoid import Sigmoid
    __all__.append('Sigmoid')
except (ImportError, AttributeError):
    Sigmoid = None

try:
    from .activation.softmax import Softmax
    __all__.append('Softmax')
except (ImportError, AttributeError):
    Softmax = None

# Regularization
try:
    from .dropout import Dropout
    __all__.append('Dropout')
except (ImportError, AttributeError):
    Dropout = None

# Losses
try:
    from .loss.mse import MSELoss
    __all__.append('MSELoss')
except (ImportError, AttributeError):
    MSELoss = None

try:
    from .loss.crossentropy import CrossEntropyLoss
    __all__.append('CrossEntropyLoss')
except (ImportError, AttributeError):
    CrossEntropyLoss = None
