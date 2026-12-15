"""Learning-rate schedules (adaptive learning rates).

Every scheduler is called once per epoch with the validation loss and
returns the learning rate to use for the next epoch.
"""
from __future__ import annotations

import math


class ConstantLR:
    def __init__(self, lr: float):
        self.lr = lr

    def step(self, epoch: int, val_loss: float) -> float:
        return self.lr


class StepDecay:
    """lr = lr0 * gamma ^ floor(epoch / step_size)"""

    def __init__(self, lr: float, step_size: int = 10, gamma: float = 0.5):
        self.lr0, self.step_size, self.gamma = lr, step_size, gamma

    def step(self, epoch: int, val_loss: float) -> float:
        return self.lr0 * self.gamma ** (epoch // self.step_size)


class ExponentialDecay:
    """lr = lr0 * exp(-k * epoch)"""

    def __init__(self, lr: float, k: float = 0.05):
        self.lr0, self.k = lr, k

    def step(self, epoch: int, val_loss: float) -> float:
        return self.lr0 * math.exp(-self.k * epoch)


class ReduceOnPlateau:
    """Multiply lr by ``factor`` when validation loss stops improving for
    ``patience`` epochs: the rate adapts to how training is going."""

    def __init__(self, lr: float, factor: float = 0.5, patience: int = 3,
                 min_lr: float = 1e-5, threshold: float = 1e-3):
        self.lr, self.factor, self.patience = lr, factor, patience
        self.min_lr, self.threshold = min_lr, threshold
        self.best, self.wait = math.inf, 0

    def step(self, epoch: int, val_loss: float) -> float:
        if val_loss < self.best - self.threshold:
            self.best, self.wait = val_loss, 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.lr = max(self.lr * self.factor, self.min_lr)
                self.wait = 0
        return self.lr


def build_scheduler(lr: float, cfg: dict):
    kind = (cfg or {}).get("type", "constant")
    opts = {k: v for k, v in (cfg or {}).items() if k != "type"}
    if kind == "constant":
        return ConstantLR(lr)
    if kind == "step":
        return StepDecay(lr, **opts)
    if kind == "exponential":
        return ExponentialDecay(lr, **opts)
    if kind == "plateau":
        return ReduceOnPlateau(lr, **opts)
    raise ValueError(f"unknown lr schedule {kind!r}")
