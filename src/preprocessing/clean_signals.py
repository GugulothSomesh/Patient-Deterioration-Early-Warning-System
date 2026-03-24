# src/preprocessing/clean_signals.py
"""
Signal cleaning: missing-value interpolation, outlier clipping,
and per-signal physiological range validation.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from src.utils.logger import logger

# Physiological plausible ranges  {signal: (lo, hi)}
PLAUSIBLE_RANGES: Dict[str, tuple] = {
    "heart_rate":   (20,  300),
    "spo2":         (50,  100),
    "respiration":  (0,   60),
    "temperature":  (25,  45),
    "bp_systolic":  (40,  300),
    "bp_diastolic": (20,  200),
    "ecg":          (-5,  5),       # mV
    "ppg":          (-1e6, 1e6),    # raw ADC
    "acc_x":        (-20, 20),
    "acc_y":        (-20, 20),
    "acc_z":        (-20, 20),
}


def clip_to_range(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Replace out-of-range values with NaN."""
    result = arr.astype(float).copy()
    result[(result < lo) | (result > hi)] = np.nan
    return result


def interpolate_nans(arr: np.ndarray, method: str = "linear",
                     max_gap: int = 32) -> np.ndarray:
    """
    Interpolate NaN gaps up to `max_gap` samples long.
    Longer gaps remain NaN (handled at window level).
    """
    s = pd.Series(arr)
    s = s.interpolate(method=method, limit=max_gap, limit_direction="both")
    return s.to_numpy(dtype=float)


def clean_signal_array(arr: np.ndarray, name: str) -> np.ndarray:
    """Apply range clipping then interpolation to a 1-D signal array."""
    arr = arr.astype(float)
    if name in PLAUSIBLE_RANGES:
        lo, hi = PLAUSIBLE_RANGES[name]
        arr = clip_to_range(arr, lo, hi)
    arr = interpolate_nans(arr)
    return arr


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert list-of-dicts (unified schema) to a flat DataFrame.
    One row per record; signal columns extracted from the nested 'signals' dict.
    """
    rows = []
    for r in records:
        flat = {
            "dataset_name": r["dataset_name"],
            "patient_id":   r["patient_id"],
            "session_id":   r["session_id"],
            "timestamp":    r["timestamp"],
            "label":        r.get("label", 0),
            "deterioration":r.get("deterioration", 0),
        }
        for sig, val in r.get("signals", {}).items():
            flat[sig] = val if val is not None else np.nan
        for prof_key, prof_val in r.get("profile", {}).items():
            flat[f"prof_{prof_key}"] = prof_val if prof_val is not None else np.nan
        rows.append(flat)
    return pd.DataFrame(rows)


def clean_dataframe(df: pd.DataFrame,
                    signal_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Clean signal columns in a flat DataFrame in-place.
    Applies range clipping and interpolation grouped by session.
    """
    if signal_cols is None:
        signal_cols = [c for c in PLAUSIBLE_RANGES if c in df.columns]

    df = df.copy()
    for session, grp_idx in df.groupby("session_id").groups.items():
        for col in signal_cols:
            if col not in df.columns:
                continue
            arr = df.loc[grp_idx, col].to_numpy(dtype=float)
            arr = clean_signal_array(arr, col)
            df.loc[grp_idx, col] = arr

    # Drop rows where ALL signal columns are NaN
    df = df.dropna(subset=[c for c in signal_cols if c in df.columns], how="all")
    df = df.reset_index(drop=True)
    logger.info(f"After cleaning: {len(df):,} rows remain")
    return df
