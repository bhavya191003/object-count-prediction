"""Mini-batch stochastic gradient descent."""
from __future__ import annotations

from typing import List

import numpy as np

from .layers import Dense


class SGD:
    """SGD with optional (Nesterov) momentum and L2 weight decay.

        g = dL/dw + weight_decay * w           (decay applied to weights, not biases)
        v = momentum * v - lr * g
        w = w + v                               (classic momentum)
        w = w + momentum * v - lr * g           (Nesterov momentum)
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False):
        self.lr = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.velocity = {}

    def step(self, layers: List[Dense]) -> None:
        for i, layer in enumerate(layers):
            for name, param in layer.params.items():
                grad = layer.grads[name]
                if self.weight_decay and name == "W":
                    grad = grad + self.weight_decay * param
                if self.momentum:
                    key = (i, name)
                    v = self.velocity.get(key)
                    if v is None:
                        v = self.velocity[key] = np.zeros_like(param)
                    v *= self.momentum
                    v -= self.lr * grad
                    if self.nesterov:
                        param += self.momentum * v - self.lr * grad
                    else:
                        param += v
                else:
                    param -= self.lr * grad
