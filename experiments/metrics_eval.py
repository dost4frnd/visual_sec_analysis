"""Evaluation metrics shared by all experiments."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve, precision_recall_curve)


def eer_from_scores(y_true, scores):
    """Equal Error Rate + threshold, plus FAR/FRR at that point."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i]), float(fpr[i]), float(fnr[i])


def classification_report(y_true, y_pred, scores=None):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if scores is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, scores)
        out["pr_auc"] = average_precision_score(y_true, scores)
        eer, thr, far, frr = eer_from_scores(y_true, scores)
        out.update({"eer": eer, "far": far, "frr": frr})
    return out


def curves(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    cm = confusion_matrix(y_true, (np.asarray(scores) >= 0.5).astype(int))
    return {"roc": (fpr, tpr), "pr": (rec, prec), "cm": cm}
