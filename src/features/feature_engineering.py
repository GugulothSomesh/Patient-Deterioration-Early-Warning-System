# src/features/feature_engineering.py
"""
Feature Engineering
===================
Extracts statistical, temporal, and physiological features
from each window (shape: window_size × n_channels).

Output: 1-D feature vector per window used as LSTM input
        and as the RL state component.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.utils.logger import logger


# ── Per-channel statistical features ─────────────────────────────────────────

def _safe(fn, arr: np.ndarray, default: float = 0.0) -> float:
    try:
        v = fn(arr)
        return float(v) if np.isfinite(v) else default
    except Exception:
        return default


def extract_statistical_features(window: np.ndarray) -> np.ndarray:
    """
    Compute per-channel features for a single window.

    Parameters
    ----------
    window : (W, C) float32 array

    Returns
    -------
    feat : 1-D float32 feature vector of length C × 9
    """
    feats = []
    for ch in range(window.shape[1]):
        sig = window[:, ch]
        valid = sig[~np.isnan(sig)]
        if len(valid) < 4:
            valid = np.zeros(4)

        feats += [
            _safe(np.mean,      valid),              # mean
            _safe(np.std,       valid),              # std
            _safe(np.min,       valid),              # min
            _safe(np.max,       valid),              # max
            _safe(lambda x: np.max(x) - np.min(x), valid),  # range
            _safe(lambda x: float(sp_stats.skew(x)), valid), # skewness
            _safe(lambda x: float(sp_stats.kurtosis(x)), valid), # kurtosis
            # linear trend slope
            _safe(lambda x: float(np.polyfit(np.arange(len(x)), x, 1)[0]), valid),
            # signal energy (normalised)
            _safe(lambda x: float(np.sum(x ** 2) / len(x)), valid),
        ]
    return np.array(feats, dtype=np.float32)


FEATURES_PER_CHANNEL = 9


def extract_batch_features(X: np.ndarray) -> np.ndarray:
    """
    Extract features for a batch of windows.

    Parameters
    ----------
    X : (N, W, C)

    Returns
    -------
    F : (N, C × 9)
    """
    N, W, C = X.shape
    F = np.zeros((N, C * FEATURES_PER_CHANNEL), dtype=np.float32)
    for i in range(N):
        F[i] = extract_statistical_features(X[i])
    logger.info(f"Features: extracted {F.shape[1]}-dim vector for {N} windows")
    return F


# ── Profile feature builder ───────────────────────────────────────────────────

def build_profile_vector(meta: Dict[str, Any],
                         profile_keys: List[str] | None = None) -> np.ndarray:
    """
    Encode a patient profile dict into a numeric vector.

    Keys used (in order): age, sex, baseline_hr, risk_score, dataset_id
    Missing values are replaced with 0.
    """
    if profile_keys is None:
        profile_keys = ["age", "sex", "baseline_hr", "risk_score", "dataset_id"]
    vec = []
    profile = meta.get("profile", {})
    for k in profile_keys:
        v = profile.get(k, 0.0)
        vec.append(float(v) if v is not None else 0.0)
    return np.array(vec, dtype=np.float32)


# ── Combined state vector ─────────────────────────────────────────────────────

def build_state_vector(
    current_features: np.ndarray,      # (F,)
    predicted_features: np.ndarray,    # (F,) from LSTM predictor
    profile_vector: np.ndarray,        # (P,)
) -> np.ndarray:
    """Concatenate current, predicted, and profile features into RL state."""
    return np.concatenate([current_features,
                           predicted_features,
                           profile_vector]).astype(np.float32)


# ── Sequence builder for LSTM ─────────────────────────────────────────────────

def build_sequences(
    F: np.ndarray,           # (N, feature_dim)
    y: np.ndarray,           # (N,)
    seq_len: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build overlapping sequences of feature vectors for LSTM training.

    Returns
    -------
    X_seq : (M, seq_len, feature_dim)
    y_seq : (M,)  — label of the last step in each sequence
    """
    N, D = F.shape
    if N < seq_len + 1:
        logger.warning(f"Not enough windows ({N}) to build sequences of length {seq_len}")
        return np.empty((0, seq_len, D), dtype=np.float32), np.empty(0, dtype=np.int32)

    xs, ys = [], []
    for i in range(N - seq_len):
        xs.append(F[i:i + seq_len])
        ys.append(y[i + seq_len])

    X_seq = np.stack(xs, axis=0).astype(np.float32)
    y_seq = np.array(ys, dtype=np.int32)
    logger.info(f"LSTM sequences: {X_seq.shape}")
    return X_seq, y_seq
