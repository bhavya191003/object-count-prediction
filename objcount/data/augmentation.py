"""On-the-fly data augmentation for flattened images.

A horizontal flip never changes how many objects a scene contains, so it is
a free way to double the variety of the training data. (Vertical flips are
not used: they would turn the ground-plane perspective upside down.)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class RandomHorizontalFlip:
    def __init__(self, input_shape: Sequence[int], p: float = 0.5):
        self.shape = tuple(int(s) for s in input_shape)  # (height, width, channels)
        self.p = p

    def __call__(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        flip = rng.random(len(X)) < self.p
        if not flip.any():
            return X
        X = X.copy()
        images = X[flip].reshape(-1, *self.shape)
        X[flip] = images[:, :, ::-1, :].reshape(flip.sum(), -1)
        return X
