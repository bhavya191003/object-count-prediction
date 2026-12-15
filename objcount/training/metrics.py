"""Classification metrics implemented with NumPy."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                          class_names: List[str]) -> Dict[str, dict]:
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    report = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        precision = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        recall = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {"precision": float(precision), "recall": float(recall),
                        "f1": float(f1), "support": int(cm[i, :].sum())}
    report["macro_avg"] = {m: float(np.mean([report[n][m] for n in class_names]))
                           for m in ("precision", "recall", "f1")}
    return report


def off_by_one_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of predictions within +-1 of the true count."""
    return float((np.abs(y_true - y_pred) <= 1).mean())


def format_report(report: Dict[str, dict], cm: Optional[np.ndarray] = None,
                  class_names: Optional[List[str]] = None) -> str:
    lines = [f"{'class':>10s} {'precision':>10s} {'recall':>10s} {'f1':>10s} {'support':>9s}"]
    for name, r in report.items():
        if name == "macro_avg":
            continue
        lines.append(f"{name:>10s} {r['precision']:10.3f} {r['recall']:10.3f} "
                     f"{r['f1']:10.3f} {r['support']:9d}")
    m = report["macro_avg"]
    lines.append(f"{'macro avg':>10s} {m['precision']:10.3f} {m['recall']:10.3f} {m['f1']:10.3f}")
    if cm is not None and class_names is not None:
        lines.append("")
        lines.append("Confusion matrix (rows = true count, cols = predicted count)")
        lines.append("      " + "".join(f"{c:>7s}" for c in class_names))
        for name, row in zip(class_names, cm):
            lines.append(f"{name:>6s}" + "".join(f"{v:7d}" for v in row))
    return "\n".join(lines)
