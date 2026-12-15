"""Mini-batch iteration."""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np


def iterate_minibatches(X: np.ndarray, y: np.ndarray, batch_size: int,
                        shuffle: bool = True, rng: Optional[np.random.Generator] = None
                        ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (X_batch, y_batch) pairs; reshuffled every call when ``shuffle``."""
    n = len(X)
    order = (rng or np.random.default_rng()).permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]
