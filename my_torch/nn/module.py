"""
Module - Base class for all neural network modules
"""

class Module:
    """
    Base class for all neural network modules.
    """

    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True


    def forward(self, *inputs):
        """
        Defines the computation performed at every call.
        Should be overridden by all subclasses.
        """
        raise NotImplementedError
    
    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)
    
    def backward(self, *grad_outputs):
        """
        Computes the gradient of the module's parameters.
        Should be overridden by all subclasses.
        """
        raise NotImplementedError
    
    def parameters(self):
        """
        Returns an iterator over module parameters.
        """
        for name, param in self._parameters.items():
            yield param
        for name, module in self._modules.items():
            yield from module.parameters()

    def zero_grad(self):
        """
        Sets gradients of all parameters to zero.
        """
        for param in self.parameters():
                param.zero_grad()

    def train(self):
        """
        Sets the module in training mode.
        """
        self.training = True
        for module in self._modules.values():
            module.train()

    def eval(self):
        """
        Sets the module in evaluation mode.
        """
        self.training = False
        for module in self._modules.values():
            module.eval()