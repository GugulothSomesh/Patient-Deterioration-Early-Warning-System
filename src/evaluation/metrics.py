# src/evaluation/metrics.py
"""
Evaluation Metrics
==================
Covers both the temporal predictor and the RL alert agent.
"""

from __future__ import annotations
from typing import Dict, Any, List

import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score,
    mean_squared_error, mean_absolute_error,
)

from src.utils.logger import logger


# ── Temporal Predictor Metrics ────────────────────────────────────────────────

def regression_metrics(y_true: np.ndarray,
                       y_pred: np.ndarray) -> Dict[str, float]:
    """MAE, RMSE, normalised RMSE for feature regression."""
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae  = float(mean_absolute_error(y_true, y_pred))
    rng  = float(y_true.max() - y_true.min()) + 1e-8
    return {
        "mae":  round(mae,  5),
        "rmse": round(rmse, 5),
        "nrmse":round(rmse / rng, 5),
    }


def deterioration_clf_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Binary classification metrics for the LSTM deterioration head."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true,    y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true,        y_pred, zero_division=0)), 4),
    }
    try:
        metrics["auroc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    except ValueError:
        metrics["auroc"] = 0.0
    try:
        metrics["auprc"] = round(float(average_precision_score(y_true, y_prob)), 4)
    except ValueError:
        metrics["auprc"] = 0.0
    return metrics


# ── RL / Alert Metrics ────────────────────────────────────────────────────────

ALERT_NAMES = ["no_alert", "low", "medium", "high", "critical"]


def rl_alert_metrics(
    actions: np.ndarray,   # (N,) int 0-4
    labels:  np.ndarray,   # (N,) int 0 or 1
    n_actions: int = 5,
) -> Dict[str, Any]:
    """
    Compute comprehensive alert quality metrics.
    Binary mapping: any action > 0 → 'alert raised'.
    """
    pred_bin = (actions > 0).astype(int)
    true_bin = labels

    tp = int(np.sum((pred_bin == 1) & (true_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (true_bin == 0)))
    tn = int(np.sum((pred_bin == 0) & (true_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (true_bin == 1)))

    precision   = tp / max(tp + fp, 1)
    recall      = tp / max(tp + fn, 1)
    f1          = 2 * precision * recall / max(precision + recall, 1e-8)
    false_alarm = fp / max(fp + tn, 1)
    miss_rate   = fn / max(fn + tp, 1)

    # Early detection: fraction of deterioration onset steps where alert raised
    # within 5 steps of onset
    early_det = _early_detection_rate(actions, labels, window=5)

    # Average detection delay (steps after onset before first alert)
    avg_delay = _average_detection_delay(actions, labels)

    # Action distribution
    action_dist = {
        ALERT_NAMES[i]: int(np.sum(actions == i))
        for i in range(min(n_actions, len(ALERT_NAMES)))
    }

    cm = confusion_matrix(true_bin, pred_bin, labels=[0, 1]).tolist()

    return {
        "precision":          round(precision,   4),
        "recall":             round(recall,      4),
        "f1_score":           round(f1,          4),
        "false_alarm_rate":   round(false_alarm, 4),
        "miss_rate":          round(miss_rate,   4),
        "early_detection_rate": round(early_det, 4),
        "avg_detection_delay":  round(avg_delay, 2),
        "confusion_matrix":     cm,
        "action_distribution":  action_dist,
        "n_total":  len(actions),
        "n_det":    int(true_bin.sum()),
        "n_normal": int((true_bin == 0).sum()),
    }


def _early_detection_rate(actions: np.ndarray,
                           labels:  np.ndarray,
                           window:  int = 5) -> float:
    """Fraction of deterioration onsets where an alert was raised within `window` steps."""
    onsets    = np.where(np.diff(labels.astype(int), prepend=0) == 1)[0]
    if len(onsets) == 0:
        return 0.0
    detected = 0
    for onset in onsets:
        end = min(onset + window, len(actions))
        if any(actions[onset:end] > 0):
            detected += 1
    return detected / len(onsets)


def _average_detection_delay(actions: np.ndarray,
                              labels:  np.ndarray) -> float:
    """Average steps between deterioration onset and first alert."""
    onsets = np.where(np.diff(labels.astype(int), prepend=0) == 1)[0]
    delays = []
    for onset in onsets:
        subsequent = np.where(actions[onset:] > 0)[0]
        if len(subsequent) > 0:
            delays.append(int(subsequent[0]))
        else:
            delays.append(len(actions) - onset)   # never detected
    return float(np.mean(delays)) if delays else 0.0
