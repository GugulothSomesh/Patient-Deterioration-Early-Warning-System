# src/preprocessing/normalization.py
"""
Signal normalization: Z-score, MinMax, and Robust scaling.
Scaler is fitted on train data only to prevent leakage.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from src.utils.logger import logger
from src.utils.io import save_pickle, load_pickle


_SCALER_MAP = {
    "zscore":  StandardScaler,
    "minmax":  MinMaxScaler,
    "robust":  RobustScaler,
}


def build_scaler(method: str = "zscore"):
    cls = _SCALER_MAP.get(method)
    if cls is None:
        raise ValueError(f"Unknown normalization method: {method}. "
                         f"Choose from {list(_SCALER_MAP)}")
    return cls()


def fit_scaler(X_train: np.ndarray, method: str = "zscore"):
    """Fit and return scaler on training data."""
    scaler = build_scaler(method)
    scaler.fit(X_train)
    return scaler


def apply_scaler(X: np.ndarray, scaler) -> np.ndarray:
    """Apply a fitted scaler; handles NaN by replacing with 0 post-scale."""
    nan_mask = np.isnan(X)
    X_clean = np.where(nan_mask, 0.0, X)
    X_scaled = scaler.transform(X_clean)
    X_scaled[nan_mask] = 0.0   # keep NaN positions as zero (neutral)
    return X_scaled


def normalize_splits(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
    method:  str = "zscore",
    save_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit scaler on train, transform all three splits.
    Optionally save the scaler to disk.
    """
    scaler = fit_scaler(X_train, method)
    X_train_n = apply_scaler(X_train, scaler)
    X_val_n   = apply_scaler(X_val,   scaler)
    X_test_n  = apply_scaler(X_test,  scaler)
    if save_path:
        save_pickle(save_path, scaler)
        logger.info(f"Scaler saved → {save_path}")
    return X_train_n, X_val_n, X_test_n


def load_scaler_and_transform(X: np.ndarray, scaler_path: Path) -> np.ndarray:
    """Load a previously saved scaler and apply it."""
    scaler = load_pickle(scaler_path)
    return apply_scaler(X, scaler)
