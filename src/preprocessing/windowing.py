# src/preprocessing/windowing.py
"""
Sliding-window segmentation with subject-aware train/val/test split.
No data leakage: split happens at subject level, not window level.
"""

from __future__ import annotations
from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd

from src.utils.logger import logger


# ── Signal columns used as model input ───────────────────────────────────────
DEFAULT_SIGNAL_COLS = [
    "ecg", "ppg", "respiration", "temperature",
    "heart_rate", "spo2", "acc_x", "acc_y", "acc_z",
]


def create_windows(
    df: pd.DataFrame,
    signal_cols: List[str],
    window_size: int = 256,
    stride: int = 64,
    min_valid_ratio: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Segment a flat DataFrame into overlapping windows.

    Parameters
    ----------
    df              : flat DataFrame (output of clean_signals.records_to_dataframe)
    signal_cols     : which columns to include
    window_size     : samples per window
    stride          : step between window starts
    min_valid_ratio : skip a window if < this fraction of values are non-NaN

    Returns
    -------
    X       : float32 array (n_windows, window_size, n_channels)
    y       : int32   array (n_windows,)  — deterioration label per window
    meta    : list of dicts with patient_id, session_id, start_idx, etc.
    """
    existing_cols = [c for c in signal_cols if c in df.columns]
    if not existing_cols:
        raise ValueError(f"None of the requested signal columns found in DataFrame. "
                         f"Available: {list(df.columns)}")

    windows_X:    List[np.ndarray]   = []
    windows_y:    List[int]          = []
    windows_meta: List[Dict[str, Any]] = []

    for session_id, sess_df in df.groupby("session_id"):
        sess_df = sess_df.sort_values("timestamp").reset_index(drop=True)
        arr = sess_df[existing_cols].to_numpy(dtype=float)   # (T, C)
        det = sess_df["deterioration"].to_numpy(dtype=int)
        n   = len(arr)

        patient_id   = sess_df["patient_id"].iloc[0]
        dataset_name = sess_df["dataset_name"].iloc[0]

        for start in range(0, n - window_size + 1, stride):
            end   = start + window_size
            chunk = arr[start:end]          # (W, C)

            # Drop window if too many NaNs
            valid_ratio = 1.0 - np.isnan(chunk).mean()
            if valid_ratio < min_valid_ratio:
                continue

            # Fill remaining NaNs with column mean (or 0)
            col_means = np.nanmean(chunk, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            for j in range(chunk.shape[1]):
                nan_mask = np.isnan(chunk[:, j])
                chunk[nan_mask, j] = col_means[j]

            label = int(np.round(det[start:end].mean()))

            windows_X.append(chunk.astype(np.float32))
            windows_y.append(label)
            windows_meta.append({
                "patient_id":   patient_id,
                "session_id":   session_id,
                "dataset_name": dataset_name,
                "start_idx":    start,
                "end_idx":      end,
                "signal_cols":  existing_cols,
            })

    if not windows_X:
        logger.warning("No valid windows created — check signal columns and data quality")
        return np.empty((0, window_size, len(existing_cols)), dtype=np.float32), \
               np.empty(0, dtype=np.int32), []

    X = np.stack(windows_X, axis=0)        # (N, W, C)
    y = np.array(windows_y, dtype=np.int32)
    logger.info(f"Created {len(X):,} windows | shape {X.shape} | "
                f"deterioration rate {y.mean():.3f}")
    return X, y, windows_meta


def subject_split(
    X:    np.ndarray,
    y:    np.ndarray,
    meta: List[Dict[str, Any]],
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
    seed: int = 42,
) -> Tuple[Tuple, Tuple, Tuple]:
    """
    Split windows by subject (not random) to prevent data leakage.

    Returns
    -------
    (X_train, y_train, meta_train),
    (X_val,   y_val,   meta_val),
    (X_test,  y_test,  meta_test)
    """
    rng = np.random.default_rng(seed)

    # Collect unique subjects
    subjects = np.array([m["patient_id"] for m in meta])
    unique_subjs = np.unique(subjects)
    rng.shuffle(unique_subjs)

    n = len(unique_subjs)
    n_train = max(1, int(n * train_frac))
    n_val   = max(1, int(n * val_frac))

    train_subjs = set(unique_subjs[:n_train])
    val_subjs   = set(unique_subjs[n_train:n_train + n_val])
    test_subjs  = set(unique_subjs[n_train + n_val:])

    def _mask(subj_set):
        return np.array([subjects[i] in subj_set for i in range(len(subjects))])

    tr_mask = _mask(train_subjs)
    va_mask = _mask(val_subjs)
    te_mask = _mask(test_subjs)

    logger.info(f"Split: train={tr_mask.sum()} val={va_mask.sum()} test={te_mask.sum()} windows")

    return (
        (X[tr_mask], y[tr_mask], [meta[i] for i in range(len(meta)) if tr_mask[i]]),
        (X[va_mask], y[va_mask], [meta[i] for i in range(len(meta)) if va_mask[i]]),
        (X[te_mask], y[te_mask], [meta[i] for i in range(len(meta)) if te_mask[i]]),
    )
