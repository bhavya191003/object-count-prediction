"""Command-line entry point.

    python main.py generate      # render the CLEVR-style dataset (PNG + labels)
    python main.py preprocess    # resize, normalise, split -> data/processed/dataset.npz
    python main.py train         # mini-batch SGD + backprop, validated every epoch
    python main.py evaluate      # test-set accuracy, per-class report, confusion matrix
    python main.py predict IMG   # predict the object count of new images
    python main.py experiments   # ReLU vs Sigmoid, depth, learning-rate schedules
    python main.py all           # generate -> preprocess -> train -> evaluate
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from objcount.config import class_names, load_config
from objcount.data.augmentation import RandomHorizontalFlip
from objcount.data.generator import generate_dataset
from objcount.data.preprocessing import load_labels, load_processed, preprocess_dataset
from objcount.nn import SGD, NeuralNetwork, build_scheduler
from objcount.predict import CountPredictor, expand_paths
from objcount.training.metrics import (accuracy, classification_report, confusion_matrix,
                                       format_report, off_by_one_accuracy)
from objcount.training.trainer import Trainer
from objcount.utils import get_logger, save_json

ROOT = os.path.dirname(os.path.abspath(__file__))


def _path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# --------------------------------------------------------------------- steps
def cmd_generate(cfg, args, log):
    d = cfg["data"]
    per_class = sum(d["split_per_class"].values())
    generate_dataset(_path(d["raw_dir"]), per_class, d["min_objects"], d["max_objects"],
                     d["render_width"], d["render_height"], seed=cfg["seed"],
                     workers=args.workers, log=log.info)
    try:
        from objcount.visualize import save_sample_grid
        paths, counts = load_labels(_path(d["raw_dir"]))
        picks = [int(np.flatnonzero(counts == c)[k]) for k in range(2)
                 for c in range(d["min_objects"], d["max_objects"] + 1)]
        save_sample_grid([paths[i] for i in picks], [int(counts[i]) for i in picks],
                         _path(os.path.join(cfg["paths"]["results_dir"], "sample_scenes.png")))
    except ImportError:
        log.info("matplotlib not installed; skipping sample grid.")


def cmd_preprocess(cfg, args, log):
    d = cfg["data"]
    preprocess_dataset(_path(d["raw_dir"]), _path(d["processed_path"]),
                       (d["input_width"], d["input_height"]), d["split_per_class"],
                       d["min_objects"], cfg["seed"], features=d["features"],
                       normalization=d["normalization"], log=log.info)


def build_model(cfg, input_dim: int) -> NeuralNetwork:
    m = cfg["model"]
    return NeuralNetwork(input_dim, m["hidden_sizes"], len(class_names(cfg)),
                         activation=m["activation"], init=m.get("init"),
                         dropout=m.get("dropout", 0.0), seed=cfg["seed"])


def train_model(cfg, data, log, quiet: bool = False):
    t = cfg["training"]
    model = build_model(cfg, data["X_train"].shape[1])
    log.info(model.summary())
    optimizer = SGD(t["learning_rate"], momentum=t["momentum"],
                    weight_decay=t["weight_decay"], nesterov=t.get("nesterov", False))
    scheduler = build_scheduler(t["learning_rate"], t["lr_schedule"])
    augment = RandomHorizontalFlip(data["input_shape"]) if t.get("augment_hflip") else None
    trainer = Trainer(model, optimizer, scheduler, batch_size=t["batch_size"], epochs=t["epochs"],
                      early_stopping_patience=t["early_stopping_patience"], augment=augment,
                      seed=cfg["seed"],
                      log=(lambda *_: None) if quiet else log.info)
    start = time.time()
    history = trainer.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    return model, trainer, history, time.time() - start


def cmd_train(cfg, args, log):
    data = load_processed(_path(cfg["data"]["processed_path"]))
    log.info(f"Train {data['X_train'].shape}, val {data['X_val'].shape}")
    model, trainer, history, seconds = train_model(cfg, data, log)

    model_path = _path(cfg["paths"]["model_path"])
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path, extra={k: data[k] for k in ("mean", "std", "features", "input_size",
                                                   "input_shape", "min_objects")})
    results_dir = _path(cfg["paths"]["results_dir"])
    save_json({"history": history, "best_epoch": trainer.best_epoch,
               "best_val_acc": max(history["val_acc"]), "train_seconds": round(seconds, 1),
               "model": model.config, "training": cfg["training"]},
              os.path.join(results_dir, "training_history.json"))
    try:
        from objcount.visualize import plot_history
        plot_history(history, os.path.join(results_dir, "training_curves.png"))
    except ImportError:
        pass
    log.info(f"Saved model to {model_path} ({seconds:.0f}s of training)")


def cmd_evaluate(cfg, args, log):
    data = load_processed(_path(cfg["data"]["processed_path"]))
    model, _ = NeuralNetwork.load(_path(cfg["paths"]["model_path"]))
    names = class_names(cfg)
    results = {}
    for split in ("train", "val", "test"):
        y_pred = model.predict(data[f"X_{split}"])
        results[split] = accuracy(data[f"y_{split}"], y_pred)
        log.info(f"{split:5s} accuracy: {results[split]:.4f}")

    y_true, y_pred = data["y_test"], model.predict(data["X_test"])
    cm = confusion_matrix(y_true, y_pred, len(names))
    report = classification_report(y_true, y_pred, names)
    log.info("Test set report\n" + format_report(report, cm, names))
    metrics = {"accuracy": results, "test_off_by_one_accuracy": off_by_one_accuracy(y_true, y_pred),
               "test_report": report, "test_confusion_matrix": cm.tolist(), "model": model.config}
    results_dir = _path(cfg["paths"]["results_dir"])
    save_json(metrics, os.path.join(results_dir, "test_metrics.json"))
    try:
        from objcount.visualize import plot_confusion_matrix
        plot_confusion_matrix(cm, names, os.path.join(results_dir, "confusion_matrix.png"))
    except ImportError:
        pass


def cmd_predict(cfg, args, log):
    predictor = CountPredictor(_path(args.model or cfg["paths"]["model_path"]))
    paths = expand_paths(args.images)
    if not paths:
        raise SystemExit("No images found.")
    counts, probs = predictor.predict_paths(paths)
    for path, count, p in zip(paths, counts, probs):
        dist = "  ".join(f"{predictor.min_objects + k}:{v:.2f}" for k, v in enumerate(p))
        print(f"{os.path.basename(path)}: predicted count = {count}  (confidence {p.max():.2f} | {dist})")


def cmd_experiments(cfg, args, log):
    """Compare activations, depth and learning-rate schedules on the same data."""
    data = load_processed(_path(cfg["data"]["processed_path"]))
    base = {"epochs": args.epochs, "early_stopping_patience": None}
    runs = [
        ("ReLU, 3 hidden layers, plateau LR (baseline)", {}, {}),
        ("Sigmoid, 3 hidden layers, plateau LR", {"activation": "sigmoid"}, {"learning_rate": 0.05}),
        ("ReLU, 1 hidden layer [512]", {"hidden_sizes": [512]}, {}),
        ("ReLU, 2 hidden layers [512, 256]", {"hidden_sizes": [512, 256]}, {}),
        ("ReLU, 4 hidden layers [512, 256, 128, 64]", {"hidden_sizes": [512, 256, 128, 64]}, {}),
        ("ReLU, constant LR 0.01", {}, {"lr_schedule": {"type": "constant"}}),
        ("ReLU, step decay LR (x0.5 every 8 epochs)", {}, {"lr_schedule": {"type": "step", "step_size": 8, "gamma": 0.5}}),
        ("ReLU, no momentum (plain mini-batch SGD, lr 0.05)", {}, {"momentum": 0.0, "nesterov": False, "learning_rate": 0.05}),
    ]
    rows = []
    for name, model_over, train_over in runs:
        run_cfg = {**cfg, "model": {**cfg["model"], **model_over},
                   "training": {**cfg["training"], **base, **train_over}}
        log.info(f"--- {name}")
        model, trainer, history, seconds = train_model(run_cfg, data, log, quiet=True)
        test_acc = accuracy(data["y_test"], model.predict(data["X_test"]))
        row = {"experiment": name, "hidden_sizes": run_cfg["model"]["hidden_sizes"],
               "activation": run_cfg["model"]["activation"],
               "lr_schedule": run_cfg["training"]["lr_schedule"]["type"],
               "best_val_acc": round(max(history["val_acc"]), 4),
               "test_acc": round(test_acc, 4), "best_epoch": trainer.best_epoch,
               "seconds": round(seconds, 1)}
        rows.append(row)
        log.info(f"    val {row['best_val_acc']:.4f} | test {row['test_acc']:.4f} | {seconds:.0f}s")

    results_dir = _path(cfg["paths"]["results_dir"])
    save_json(rows, os.path.join(results_dir, "experiments.json"))
    lines = [f"Each run: {args.epochs} epochs, batch size {cfg['training']['batch_size']}, "
             f"best-validation checkpoint evaluated on the test set.", "",
             "| Experiment | Best val acc | Test acc | Best epoch |", "|---|---|---|---|"]
    lines += [f"| {r['experiment']} | {r['best_val_acc']:.2%} | {r['test_acc']:.2%} | {r['best_epoch']} |"
              for r in rows]
    with open(os.path.join(results_dir, "experiments.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log.info("\n" + "\n".join(lines))


def cmd_all(cfg, args, log):
    for step in (cmd_generate, cmd_preprocess, cmd_train, cmd_evaluate):
        step(cfg, args, log)


# ---------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description="Object count prediction with a from-scratch MLP")
    parser.add_argument("--config", default="configs/default.json")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("generate", "all"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=None, help="processes for image rendering")
    sub.add_parser("preprocess")
    sub.add_parser("train")
    sub.add_parser("evaluate")
    p = sub.add_parser("predict")
    p.add_argument("images", nargs="+", help="image files and/or folders")
    p.add_argument("--model", default=None, help="path to a saved model (.npz)")
    p = sub.add_parser("experiments")
    p.add_argument("--epochs", type=int, default=25)

    args = parser.parse_args()
    cfg = load_config(_path(args.config))
    log_file = None
    if args.command in ("train", "evaluate", "experiments", "all"):
        log_file = _path(os.path.join("logs", f"{args.command}.log"))
    log = get_logger(log_file=log_file)
    commands = {"generate": cmd_generate, "preprocess": cmd_preprocess, "train": cmd_train,
                "evaluate": cmd_evaluate, "predict": cmd_predict,
                "experiments": cmd_experiments, "all": cmd_all}
    commands[args.command](cfg, args, log)


if __name__ == "__main__":
    main()
