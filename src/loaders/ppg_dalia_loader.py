# src/loaders/ppg_dalia_loader.py
"""
PPG-DaLiA Dataset Loader
=========================
Dataset: PPG Dataset for Motion Compensation and Heart Rate Estimation
Source : https://ubicomp.eti.uni-siegen.de/home/datasets/sensors19/

Expected directory layout
─────────────────────────
D:/Datasets/PPG-DaLiA/PPG_FieldStudy/
    S1/S1.pkl
    S2/S2.pkl
    ...
    S15/S15.pkl

Pickle schema
─────────────
{
  'signal': {
      'chest': {
          'ACC':  (N,3)  700 Hz
          'ECG':  (N,1)  700 Hz
          'EDA':  (N,1)  700 Hz
          'EMG':  (N,1)  700 Hz
          'Resp': (N,1)  700 Hz
          'Temp': (N,1)  700 Hz
      },
      'wrist': {
          'ACC':  (M,3)  32 Hz
          'BVP':  (K,1)  64 Hz
          'EDA':  (L,1)  4  Hz
          'TEMP': (L,1)  4  Hz
      }
  },
  'label':    (N,)  700 Hz  — activity label 0-7
  'activity': (N,)  same (alias)
}

Activity labels: 1=sitting, 2=stairs, 3=tables, 4=walking, 5=cycling,
                 6=driving, 7=lunch, 8=class (varies by study protocol)

Deterioration mapping: not a clinical deterioration dataset; 
  high-motion activities (cycling, stairs) mapped as higher physiological stress.
"""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from scipy.signal import resample_poly

from src.utils.logger import logger


CHEST_FS     = 700
WRIST_BVP_FS = 64
WRIST_ACC_FS = 32


def _resample(signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    if orig_fs == target_fs:
        return signal
    from math import gcd
    g = gcd(int(target_fs), int(orig_fs))
    up, down = int(target_fs) // g, int(orig_fs) // g
    if signal.ndim == 1:
        return resample_poly(signal, up, down)
    return np.column_stack([resample_poly(signal[:, i], up, down)
                            for i in range(signal.shape[1])])


def _activity_to_deterioration(label: int) -> int:
    """Map activity label to a proxy deterioration indicator."""
    HIGH_EFFORT = {2, 5}   # stairs, cycling
    return 1 if label in HIGH_EFFORT else 0


def _load_subject(pkl_path: Path, target_fs: int = 32) -> List[Dict[str, Any]]:
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    subject_id = pkl_path.parent.name
    logger.info(f"  Loading PPG-DaLiA {subject_id}")

    chest  = raw["signal"]["chest"]
    wrist  = raw["signal"]["wrist"]
    labels = (raw.get("activity") or raw.get("label", np.zeros(1))).squeeze()

    ecg  = resample_poly(_resample(chest["ECG"].squeeze(), CHEST_FS, target_fs),
                         1, 1) if CHEST_FS != target_fs else chest["ECG"].squeeze()
    # Simpler pattern — reuse helper
    ecg  = _resample(chest["ECG"].squeeze(),  CHEST_FS,     target_fs)
    resp = _resample(chest["Resp"].squeeze(), CHEST_FS,     target_fs)
    temp = _resample(chest["Temp"].squeeze(), CHEST_FS,     target_fs)
    bvp  = _resample(wrist["BVP"].squeeze(),  WRIST_BVP_FS, target_fs)
    acc  = _resample(wrist["ACC"],             WRIST_ACC_FS, target_fs)
    lbl  = _resample(labels.astype(float),    CHEST_FS,     target_fs)
    lbl  = np.round(lbl).astype(int)

    n = min(len(ecg), len(resp), len(temp), len(bvp), len(acc), len(lbl))
    ecg  = ecg[:n]; resp = resp[:n]; temp = temp[:n]
    bvp  = bvp[:n]; acc  = acc[:n]; lbl  = lbl[:n]

    records: List[Dict[str, Any]] = []
    for i in range(n):
        records.append({
            "dataset_name": "ppg_dalia",
            "patient_id":   subject_id,
            "session_id":   f"{subject_id}_0",
            "timestamp":    i / target_fs,
            "signals": {
                "ecg":         float(ecg[i]),
                "ppg":         float(bvp[i]),
                "respiration": float(resp[i]),
                "temperature": float(temp[i]),
                "heart_rate":  None,
                "spo2":        None,
                "acc_x":       float(acc[i, 0]),
                "acc_y":       float(acc[i, 1]),
                "acc_z":       float(acc[i, 2]),
            },
            "profile": {
                "age":         None,
                "sex":         None,
                "baseline_hr": None,
                "risk_score":  0.0,
                "dataset_id":  1,
            },
            "label":         int(lbl[i]),
            "deterioration": _activity_to_deterioration(int(lbl[i])),
        })
    return records


def load_ppg_dalia(root: str | Path,
                   subjects: List[str] | None = None,
                   target_fs: int = 32) -> List[Dict[str, Any]]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"PPG-DaLiA root not found: {root}")

    all_subdirs = sorted([d.name for d in root.iterdir()
                          if d.is_dir() and d.name.startswith("S")])
    want = set(subjects) if subjects else set(all_subdirs)

    all_records: List[Dict[str, Any]] = []
    for subj in sorted(want):
        pkl = root / subj / f"{subj}.pkl"
        if not pkl.exists():
            logger.warning(f"PPG-DaLiA: {pkl} not found — skipping")
            continue
        try:
            recs = _load_subject(pkl, target_fs=target_fs)
            all_records.extend(recs)
            logger.info(f"  → {len(recs):,} samples from {subj}")
        except Exception as exc:
            logger.error(f"PPG-DaLiA: failed {subj}: {exc}")

    logger.info(f"PPG-DaLiA total: {len(all_records):,} samples")
    return all_records
