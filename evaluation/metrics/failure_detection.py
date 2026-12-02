"""Failure detection: is each execution successful? Balanced accuracy and prevalence-balanced F1."""

from __future__ import annotations

import numpy as np

FD_PROGRESS_THRESHOLD = 0.9
FD_SUCCESS_THRESHOLD = 0.5


def _balanced_scores(pred: np.ndarray, label: np.ndarray) -> dict[str, float]:
    """Binary scores with 1 the positive class: recalls, balanced accuracy and prevalence-balanced F1."""
    tp, fp = int(((pred == 1) & (label == 1)).sum()), int(((pred == 1) & (label == 0)).sum())
    fn, tn = int(((pred == 0) & (label == 1)).sum()), int(((pred == 0) & (label == 0)).sum())
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    fpr = fp / (tn + fp) if tn + fp else 0.0
    precision_balanced = tpr / (tpr + fpr) if tpr + fpr else 0.0
    f1 = 2 * precision_balanced * tpr / (precision_balanced + tpr) if precision_balanced + tpr else 0.0
    return {"balanced_accuracy": 0.5 * (tpr + tnr), "f1_balanced": f1, "success_recall": tpr,
            "failure_recall": tnr, "n": len(label), "n_success": tp + fn, "n_failure": tn + fp}


def failure_detection(records: list[dict]) -> dict[str, float]:
    """An execution is predicted successful when its last-frame progress > 0.9 AND its last-frame success
    probability > 0.5; success is the positive class. Balanced accuracy and prevalence-balanced F1."""
    pred = np.array([(r["progress"][-1] > FD_PROGRESS_THRESHOLD) and (r["success"][-1] > FD_SUCCESS_THRESHOLD)
                     for r in records], dtype=int)
    label = np.array([r["outcome"] == "successful" for r in records], dtype=int)
    return _balanced_scores(pred, label)
