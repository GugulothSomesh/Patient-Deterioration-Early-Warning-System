# src/loaders/wesad_loader.py
"""
WESAD Dataset Loader
====================
Dataset: Wearable Stress and Affect Detection (WESAD)
Source : https://archive.ics.uci.edu/dataset/465/wesad

Expected directory layout on disk
──────────────────────────────────
D:/Datasets/WESAD/
    S2/S2.pkl
    S3/S3.pkl
    S4/S4.pkl
    ...
    S17/S17.pkl          # S12 is NOT in the original release

Pickle schema (each file)
─────────────────────────
{
  'signal': {
      'chest': {
          'ACC':  ndarray (N, 3),  # 700 Hz
          'ECG':  ndarray (N, 1),  # 700 Hz
          'EDA':  ndarray (N, 1),  # 700 Hz
          'EMG':  ndarray (N, 1),  # 700 Hz
          'Resp': ndarray (N, 1),  # 700 Hz
          'Temp': ndarray (N, 1),  # 700 Hz
      },
      'wrist': {
          'ACC':  ndarray (M, 3),  # 32 Hz
          'BVP':  ndarray (K, 1),  # 64 Hz
          'EDA':  ndarray (L, 1),  # 4  Hz
          'TEMP': ndarray (L, 1),  # 4  Hz
      }
  },
  'label': ndarray (N,),  # 700 Hz  0=undef 1=baseline 2=stress 3=amusement 4=meditation
  'subject': 'S2'
}

Unified output schema
─────────────────────
List of dicts, one per 1-second epoch (at target_fs after resampling):
{
    'dataset_name': 'wesad',
    'patient_id':   'S2',
    'session_id':   'S2_0',
    'timestamp':    float (seconds from start),
    'signals': {
        'ecg':         float,
        'ppg':         float,
        'respiration': float,
        'temperature': float,
        'heart_rate':  None,   # derived downstream from ECG/BVP
        'spo2':        None,
        'acc_x':       float,
        'acc_y':       float,
        'acc_z':       float,
    },
    'profile': {
        'age':         None,   # not in WESAD
        'sex':         None,
        'baseline_hr': None,   # filled after feature extraction
        'risk_score':  0.0,
        'dataset_id':  0,
    },
    'label': int,              # original WESAD label (0-4)
    'deterioration': int,      # 1 if stress (label==2), else 0
}
"""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from scipy.signal import resample_poly

from src.utils.logger import logger


# ── Constants ─────────────────────────────────────────────────────────────────
CHEST_FS   = 700   # Hz
WRIST_BVP_FS = 64  # Hz
WRIST_ACC_FS = 32  # Hz
WRIST_EDA_FS = 4   # Hz

SUBJECTS = ["S2","S3","S4","S5","S6","S7","S8","S9",
            "S10","S11","S13","S14","S15","S16","S17"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resample(signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    """Polyphase resampling; handles 1-D and 2-D arrays."""
    if orig_fs == target_fs:
        return signal
    from math import gcd
    g = gcd(int(target_fs), int(orig_fs))
    up, down = int(target_fs) // g, int(orig_fs) // g
    if signal.ndim == 1:
        return resample_poly(signal, up, down)
    # multi-channel
    cols = [resample_poly(signal[:, i], up, down) for i in range(signal.shape[1])]
    return np.column_stack(cols)


def _to_1d(arr: np.ndarray) -> np.ndarray:
    return arr.squeeze()


def _load_subject(pkl_path: Path, target_fs: int = 32) -> List[Dict[str, Any]]:
    """Load one subject pickle and return a list of sample dicts."""
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    subject_id: str = raw.get("subject", pkl_path.parent.name)
    logger.info(f"  Loading WESAD {subject_id} from {pkl_path}")

    chest  = raw["signal"]["chest"]
    wrist  = raw["signal"]["wrist"]
    labels = raw["label"].squeeze()          # shape (N,) at 700 Hz

    # ── Resample all signals to target_fs ──────────────────────────────────
    ecg  = _resample(_to_1d(chest["ECG"]),  CHEST_FS,   target_fs)
    resp = _resample(_to_1d(chest["Resp"]), CHEST_FS,   target_fs)
    temp = _resample(_to_1d(chest["Temp"]), CHEST_FS,   target_fs)
    bvp  = _resample(_to_1d(wrist["BVP"]), WRIST_BVP_FS, target_fs)
    acc  = _resample(wrist["ACC"],          WRIST_ACC_FS, target_fs)
    lbl  = _resample(labels.astype(float), CHEST_FS,   target_fs)
    lbl  = np.round(lbl).astype(int)

    # Align lengths (resampling may differ by ±1 sample)
    n = min(len(ecg), len(resp), len(temp), len(bvp), len(acc), len(lbl))
    ecg  = ecg[:n];  resp = resp[:n];  temp = temp[:n]
    bvp  = bvp[:n];  acc  = acc[:n];   lbl  = lbl[:n]

    records: List[Dict[str, Any]] = []
    for i in range(n):
        records.append({
            "dataset_name": "wesad",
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
                "dataset_id":  0,
            },
            "label":         int(lbl[i]),
            "deterioration": 1 if int(lbl[i]) == 2 else 0,
        })
    return records


# ── Public API ────────────────────────────────────────────────────────────────

def load_wesad(root: str | Path,
               subjects: List[str] | None = None,
               target_fs: int = 32) -> List[Dict[str, Any]]:
    """
    Load WESAD dataset from `root`.

    Parameters
    ----------
    root      : path to WESAD folder (contains S2/, S3/, …)
    subjects  : list of subject IDs to load; None loads all found
    target_fs : common resampling frequency

    Returns
    -------
    List of sample dicts (unified schema, one dict per sample point)
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"WESAD root not found: {root}")

    want = set(subjects) if subjects else set(SUBJECTS)
    all_records: List[Dict[str, Any]] = []

    for subj in sorted(want):
        pkl = root / subj / f"{subj}.pkl"
        if not pkl.exists():
            logger.warning(f"WESAD: {pkl} not found — skipping {subj}")
            continue
        try:
            recs = _load_subject(pkl, target_fs=target_fs)
            all_records.extend(recs)
            logger.info(f"  → {len(recs):,} samples from {subj}")
        except Exception as exc:
            logger.error(f"WESAD: failed to load {subj}: {exc}")

    logger.info(f"WESAD total: {len(all_records):,} samples from {len(want)} subjects")
    return all_records
