"""Mini-batch SGD training loop with validation, LR scheduling and early stopping."""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ..data.loader import iterate_minibatches
from ..nn.losses import SoftmaxCrossEntropy
from ..nn.network import NeuralNetwork
from ..nn.optimizers import SGD
from .metrics import accuracy


class Trainer:
    def __init__(self, model: NeuralNetwork, optimizer: SGD, scheduler, batch_size: int = 64,
                 epochs: int = 50, early_stopping_patience: Optional[int] = 10,
                 augment: Optional[Callable] = None, seed: int = 0, log=print):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = SoftmaxCrossEntropy()
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = early_stopping_patience
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.log = log
        self.history: Dict[str, List[float]] = {k: [] for k in
                                                ("train_loss", "train_acc", "val_loss", "val_acc", "lr")}
        self.best_epoch = 0

    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 2048):
        losses, preds = [], []
        for i in range(0, len(X), batch_size):
            logits = self.model.forward(X[i:i + batch_size])
            losses.append(self.loss_fn.forward(logits, y[i:i + batch_size]) * len(logits))
            preds.append(logits.argmax(axis=1))
        return sum(losses) / len(X), accuracy(y, np.concatenate(preds))

    def train_epoch(self, X: np.ndarray, y: np.ndarray):
        total_loss, correct = 0.0, 0
        layers = self.model.dense_layers
        for xb, yb in iterate_minibatches(X, y, self.batch_size, shuffle=True, rng=self.rng):
            if self.augment is not None:
                xb = self.augment(xb, self.rng)                     # e.g. random flips
            logits = self.model.forward(xb, training=True)          # forward pass
            total_loss += self.loss_fn.forward(logits, yb) * len(yb)
            correct += int((logits.argmax(axis=1) == yb).sum())
            self.model.backward(self.loss_fn.backward())            # backpropagation
            self.optimizer.step(layers)                              # SGD update
        return total_loss / len(X), correct / len(X)

    def fit(self, X_train, y_train, X_val, y_val) -> Dict[str, List[float]]:
        best_acc, best_loss, best_weights, wait = -1.0, np.inf, None, 0
        for epoch in range(self.epochs):
            start = time.time()
            train_loss, train_acc = self.train_epoch(X_train, y_train)
            val_loss, val_acc = self.evaluate(X_val, y_val)
            lr = self.optimizer.lr
            for key, value in zip(self.history, (train_loss, train_acc, val_loss, val_acc, lr)):
                self.history[key].append(float(value))

            improved = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
            if improved:
                best_acc, best_loss, best_weights, wait = val_acc, val_loss, self.model.get_weights(), 0
                self.best_epoch = epoch + 1
            else:
                wait += 1
            self.log(f"epoch {epoch + 1:3d}/{self.epochs} | lr {lr:.4f} | "
                     f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                     f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.1f}s"
                     + ("  *" if improved else ""))

            if not np.isfinite(train_loss):
                self.log("Training diverged (non-finite loss); stopping.")
                break
            if self.patience and wait >= self.patience:
                self.log(f"Early stopping: no val-accuracy gain for {self.patience} epochs.")
                break
            self.optimizer.lr = self.scheduler.step(epoch + 1, val_loss)

        if best_weights is not None:
            self.model.set_weights(best_weights)
            self.log(f"Restored best weights from epoch {self.best_epoch} (val acc {best_acc:.4f}).")
        return self.history
