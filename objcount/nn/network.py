"""Feedforward neural network (multi-layer perceptron)."""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import numpy as np

from .activations import get_activation
from .layers import Dense
from .losses import softmax
from .regularization import Dropout


class NeuralNetwork:
    """input -> [Dense -> activation -> Dropout] x len(hidden_sizes) -> Dense -> logits"""

    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], num_classes: int,
                 activation: str = "relu", init: Optional[str] = None, dropout: float = 0.0,
                 seed: int = 0, dtype=np.float32):
        self.config = {"input_dim": int(input_dim), "hidden_sizes": [int(h) for h in hidden_sizes],
                       "num_classes": int(num_classes), "activation": activation,
                       "init": init or ("he" if activation == "relu" else "xavier"),
                       "dropout": float(dropout)}
        rng = np.random.default_rng(seed)
        self.layers: List = []
        prev = input_dim
        for size in hidden_sizes:
            self.layers.append(Dense(prev, size, init=self.config["init"], rng=rng, dtype=dtype))
            self.layers.append(get_activation(activation))
            if dropout > 0:
                self.layers.append(Dropout(dropout, rng=rng))
            prev = size
        self.layers.append(Dense(prev, num_classes, init="xavier", rng=rng, dtype=dtype))

    # ---------------------------------------------------------------- passes
    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    @property
    def dense_layers(self) -> List[Dense]:
        return [layer for layer in self.layers if isinstance(layer, Dense)]

    def num_parameters(self) -> int:
        return int(sum(p.size for layer in self.dense_layers for p in layer.params.values()))

    # ------------------------------------------------------------ inference
    def predict_proba(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        return np.concatenate([softmax(self.forward(X[i:i + batch_size]))
                               for i in range(0, len(X), batch_size)])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ---------------------------------------------------------- persistence
    def get_weights(self) -> List[Dict[str, np.ndarray]]:
        return [{k: v.copy() for k, v in layer.params.items()} for layer in self.dense_layers]

    def set_weights(self, weights: List[Dict[str, np.ndarray]]) -> None:
        for layer, params in zip(self.dense_layers, weights):
            for k, v in params.items():
                layer.params[k][...] = v

    def save(self, path: str, extra: Optional[Dict[str, np.ndarray]] = None) -> None:
        arrays = {"config": np.asarray(json.dumps(self.config))}
        for i, params in enumerate(self.get_weights()):
            for k, v in params.items():
                arrays[f"layer{i}_{k}"] = v
        for k, v in (extra or {}).items():
            arrays[f"extra_{k}"] = np.asarray(v)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str):
        """Returns (network, extra_arrays)."""
        with np.load(path, allow_pickle=False) as data:
            config = json.loads(str(data["config"]))
            net = cls(**config)
            weights = [{"W": data[f"layer{i}_W"], "b": data[f"layer{i}_b"]}
                       for i in range(len(net.dense_layers))]
            extra = {k[len("extra_"):]: data[k] for k in data.files if k.startswith("extra_")}
        net.set_weights(weights)
        return net, extra

    def summary(self) -> str:
        dims = [self.config["input_dim"], *self.config["hidden_sizes"], self.config["num_classes"]]
        arch = " -> ".join(str(d) for d in dims)
        return (f"MLP {arch} | activation={self.config['activation']} "
                f"| init={self.config['init']} | dropout={self.config['dropout']} | params={self.num_parameters():,}")
