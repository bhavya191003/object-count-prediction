"""Fully connected (dense) layer."""
from __future__ import annotations

from typing import Optional

import numpy as np


class Dense:
    """y = x W + b

    Backward pass, for upstream gradient G = dL/dy (batch x out):
        dL/dW = x^T G
        dL/db = sum over batch of G
        dL/dx = G W^T
    """
    name = "dense"

    def __init__(self, in_features: int, out_features: int, init: str = "he",
                 rng: Optional[np.random.Generator] = None, dtype=np.float32):
        rng = rng or np.random.default_rng()
        if init == "he":          # good default for ReLU
            std = np.sqrt(2.0 / in_features)
        elif init == "xavier":    # good default for sigmoid / tanh
            std = np.sqrt(2.0 / (in_features + out_features))
        else:
            raise ValueError(f"unknown init {init!r}")
        self.params = {
            "W": rng.normal(0.0, std, size=(in_features, out_features)).astype(dtype),
            "b": np.zeros(out_features, dtype=dtype),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad: np.ndarray) -> np.ndarray:
        self.grads["W"] = self.x.T @ grad
        self.grads["b"] = grad.sum(axis=0)
        return grad @ self.params["W"].T
