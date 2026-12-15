"""Dropout regularisation."""
from __future__ import annotations

from typing import Optional

import numpy as np


class Dropout:
    """Inverted dropout: during training each unit is zeroed with probability
    ``rate`` and the survivors are scaled by 1 / (1 - rate), so no rescaling is
    needed at inference time. The backward pass applies the same mask."""
    name = "dropout"

    def __init__(self, rate: float, rng: Optional[np.random.Generator] = None):
        if not 0.0 <= rate < 1.0:
            raise ValueError("dropout rate must be in [0, 1)")
        self.rate = rate
        self.rng = rng or np.random.default_rng()
        self.mask = None

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        if not training or self.rate == 0.0:
            self.mask = None
            return x
        self.mask = ((self.rng.random(x.shape) >= self.rate) / (1.0 - self.rate)).astype(x.dtype)
        return x * self.mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad if self.mask is None else grad * self.mask
