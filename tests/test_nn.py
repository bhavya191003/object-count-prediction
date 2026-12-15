"""Unit tests: numerical gradient check for backpropagation and other sanity checks."""
import numpy as np
import pytest

from objcount.nn import SGD, Dropout, NeuralNetwork, SoftmaxCrossEntropy, build_scheduler
from objcount.training.metrics import accuracy, confusion_matrix


def _numerical_grad(f, param, eps=1e-6):
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = param[idx]
        param[idx] = old + eps
        plus = f()
        param[idx] = old - eps
        minus = f()
        param[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


@pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh"])
def test_backprop_matches_numerical_gradient(activation):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 8))
    y = rng.integers(0, 5, size=6)
    net = NeuralNetwork(8, [7, 6], 5, activation=activation, seed=1, dtype=np.float64)
    loss_fn = SoftmaxCrossEntropy()

    loss_fn.forward(net.forward(X, training=True), y)
    net.backward(loss_fn.backward())
    analytic = [{k: v.copy() for k, v in layer.grads.items()} for layer in net.dense_layers]

    def loss():
        return loss_fn.forward(net.forward(X), y)

    for layer, grads in zip(net.dense_layers, analytic):
        for name, param in layer.params.items():
            numeric = _numerical_grad(loss, param)
            rel = np.abs(numeric - grads[name]).max() / (np.abs(numeric).max() + 1e-12)
            assert rel < 1e-5, f"{activation} {name}: relative error {rel:.2e}"


def test_network_can_overfit_tiny_dataset():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 10)).astype(np.float32)
    y = rng.integers(0, 5, size=40)
    net = NeuralNetwork(10, [32], 5, seed=0)
    opt, loss_fn = SGD(0.1, momentum=0.9), SoftmaxCrossEntropy()
    for _ in range(300):
        loss_fn.forward(net.forward(X, training=True), y)
        net.backward(loss_fn.backward())
        opt.step(net.dense_layers)
    assert accuracy(y, net.predict(X)) == 1.0


def test_save_and_load_roundtrip(tmp_path):
    net = NeuralNetwork(12, [8, 4], 5, activation="sigmoid", seed=3)
    X = np.random.default_rng(1).normal(size=(5, 12)).astype(np.float32)
    path = str(tmp_path / "m.npz")
    net.save(path, extra={"mean": np.zeros(12)})
    loaded, extra = NeuralNetwork.load(path)
    np.testing.assert_allclose(net.predict_proba(X), loaded.predict_proba(X), rtol=1e-6)
    assert extra["mean"].shape == (12,)


def test_reduce_on_plateau_halves_lr():
    sched = build_scheduler(0.1, {"type": "plateau", "factor": 0.5, "patience": 2})
    lrs = [sched.step(e, loss) for e, loss in enumerate([1.0, 0.9, 0.9, 0.9, 0.9, 0.9])]
    assert lrs[-1] < 0.1


def test_confusion_matrix():
    cm = confusion_matrix(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]


def test_dropout_scales_and_is_disabled_at_inference():
    x = np.ones((2000, 50), dtype=np.float32)
    layer = Dropout(0.4, rng=np.random.default_rng(0))
    out = layer.forward(x, training=True)
    assert abs(out.mean() - 1.0) < 0.02          # inverted dropout keeps the expectation
    assert np.allclose(layer.backward(np.ones_like(x)), layer.mask)
    assert np.array_equal(layer.forward(x, training=False), x)
