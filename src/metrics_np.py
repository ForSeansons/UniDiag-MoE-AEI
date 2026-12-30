#!/usr/bin/env python3
"""
Pure-NumPy Evaluation Metrics (metrics_np.py)
=============================================
Zero-dependency exact implementations of Accuracy, Macro-Precision, Macro-Recall,
Macro/Per-Class F1, and tie-aware ROC-AUC so container images never require scikit-learn.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Any
import numpy as np


def per_class_prf_np(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(list(y_true))
    yp = np.asarray(list(y_pred))
    if labels is None:
        uniq = sorted(set(yt.tolist()))
        if not uniq:
            uniq = sorted(set(yp.tolist()))
    else:
        uniq = list(labels)
    precs = np.zeros(len(uniq), dtype=np.float64)
    recs = np.zeros(len(uniq), dtype=np.float64)
    f1s = np.zeros(len(uniq), dtype=np.float64)
    for i, c in enumerate(uniq):
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        precs[i] = (tp / (tp + fp)) if (tp + fp) > 0.0 else (1.0 if fn == 0.0 else 0.0)
        recs[i] = (tp / (tp + fn)) if (tp + fn) > 0.0 else 1.0
        denom = 2.0 * tp + fp + fn
        f1s[i] = (2.0 * tp / denom) if denom > 0.0 else (1.0 if (fp == 0.0 and fn == 0.0) else 0.0)
    return precs, recs, f1s


def per_class_f1_np(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    _, _, f1s = per_class_prf_np(y_true, y_pred, labels=labels)
    return f1s


def macro_f1_np(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> float:
    f1s = per_class_f1_np(y_true, y_pred, labels=labels)
    return float(np.mean(f1s)) if len(f1s) > 0 else 0.0


def classification_metrics_pct(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> Dict[str, float]:
    """Returns conventional universally recognized classification metrics in %: Acc, Precision, Recall, F1."""
    yt = np.asarray(list(y_true))
    yp = np.asarray(list(y_pred))
    if len(yt) == 0:
        return {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    acc = float(np.mean(yt == yp) * 100.0)
    precs, recs, f1s = per_class_prf_np(yt, yp, labels=labels)
    return {
        "acc": round(acc, 2),
        "precision": round(float(np.mean(precs) * 100.0), 2),
        "recall": round(float(np.mean(recs) * 100.0), 2),
        "f1": round(float(np.mean(f1s) * 100.0), 2),
    }


def roc_auc_np(y_true_binary: Sequence[int], y_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney-Wilcoxon / trapezoidal ROC-AUC in [0, 1]."""
    y = np.asarray(y_true_binary, dtype=np.int64).ravel()
    s = np.asarray(y_scores, dtype=np.float64).ravel()
    pos_m = (y == 1)
    neg_m = (y == 0)
    n_pos = int(np.sum(pos_m))
    n_neg = int(np.sum(neg_m))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    N = len(s_sorted)
    ranks = np.empty(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i + 1
        while j < N and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos_m]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (float(n_pos) * float(n_neg))
    return float(min(max(auc, 0.0), 1.0))
