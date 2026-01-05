# -*- coding: utf-8 -*-
"""
Learning Rate Schedulers
"""


class StepLR:
    """
    Reduit le learning rate par gamma tous les step_size epochs

    Exemple: lr=0.1, step_size=10, gamma=0.1
        Epoch 1-10:  lr = 0.1
        Epoch 11-20: lr = 0.01
        Epoch 21-30: lr = 0.001
    """

    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.epoch = 0
        self.initial_lr = optimizer.lr

    def step(self):
        self.epoch += 1
        if self.epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma

    def get_lr(self):
        return self.optimizer.lr


class ExponentialLR:
    """
    Decay exponentiel: lr = lr * gamma^epoch
    """

    def __init__(self, optimizer, gamma=0.95):
        self.optimizer = optimizer
        self.gamma = gamma
        self.epoch = 0
        self.initial_lr = optimizer.lr

    def step(self):
        self.epoch += 1
        self.optimizer.lr = self.initial_lr * (self.gamma ** self.epoch)

    def get_lr(self):
        return self.optimizer.lr


class ReduceLROnPlateau:
    """
    Reduit le lr quand une metrique stagne

    Exemple: patience=5
        Si val_acc ne s'ameliore pas pendant 5 epochs,
        le lr est multiplie par factor
    """

    def __init__(self, optimizer, mode='max', factor=0.1, patience=10):
        """
        Args:
            optimizer: l'optimizer a modifier
            mode: 'min' (loss) ou 'max' (accuracy)
            factor: multiplicateur du lr
            patience: epochs sans amelioration avant reduction
        """
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.best = None
        self.num_bad_epochs = 0
        self.initial_lr = optimizer.lr

    def step(self, metric):
        """Appeler apres chaque epoch avec la metrique a monitorer"""
        if self.best is None:
            self.best = metric
            return

        if self._is_better(metric):
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs >= self.patience:
                self.optimizer.lr *= self.factor
                self.num_bad_epochs = 0

    def _is_better(self, metric):
        if self.mode == 'max':
            return metric > self.best
        return metric < self.best

    def get_lr(self):
        return self.optimizer.lr
