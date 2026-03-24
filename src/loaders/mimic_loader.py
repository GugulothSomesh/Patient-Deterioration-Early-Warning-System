# src/loaders/mimic_loader.py
"""
MIMIC-III Dataset Loader
========================
Dataset: Medical Information Mart for Intensive Care III
Source : https://physionet.org/content/mimiciii/1.4/

Required files (standard MIMIC-III CSV export — compressed or uncompressed)
────────────────────────────────────────────────────────────────────────────
D:/Datasets/MIMIC-III/
    PATIENTS.csv         (or .csv.gz)
    ADMISSIONS.csv
    ICUSTAYS.csv
    CHARTEVENTS.csv      ← very large (30 GB+); loaded in chunks

CHARTEVENTS ITEMIDs used (MetaVision + CareVue)
───────────────────────────────────────────────
  Heart Rate:         211, 220045
  SpO2:               646, 220277
  Respiratory Rate:   615, 618, 220210
  Temperature (°C):   223762
  Temperature (°F):   223761
  BP Systolic:        51, 442, 455, 6701, 220179, 220050
  BP Diastolic:       8368, 8440, 8441, 8555, 220180, 220051

Output: unified schema dicts (one per chart event row kept as a sample)
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from src.utils.logger import logger


# ── ITEMID maps ───────────────────────────────────────────────────────────────
_VITAL_ITEMIDS: Dict[str, List[int]] = {
    "heart_rate":   [211, 220045],
    "spo2":         [646, 220277],
    "respiration":  [615, 618, 220210],
    "temperature":  [223762, 223761],
    "bp_systolic":  [51, 442, 455, 6701, 220179, 220050],
    "bp_diastolic": [8368, 8440, 8441, 8555, 220180, 220051],
}
_F_TO_C = lambda f: (f - 32) / 1.8
_TEMP_F_IDS = {223761}

_ALL_ITEM_IDS = sorted({iid for ids in _VITAL_ITEMIDS.values() for iid in ids})
_ITEMID_TO_SIGNAL: Dict[int, str] = {
    iid: sig
    for sig, ids in _VITAL_ITEMIDS.items()
    for iid in ids
}


# ── CSV reading helpers ───────────────────────────────────────────────────────

def _find_csv(root: Path, stem: str) -> Path:
    """Return .csv or .csv.gz path for a given stem."""
    for suffix in [".csv", ".csv.gz"]:
        p = root / (stem + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Cannot find {stem}.csv or {stem}.csv.gz in {root}"
    )


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    logger.debug(f"Reading {path.name} …")
    return pd.read_csv(path, low_memory=False, **kwargs)


# ── Core loader ───────────────────────────────────────────────────────────────

def load_mimic3(root: str | Path,
                max_patients: int = 500,
                chunk_size: int = 100_000) -> List[Dict[str, Any]]:
    """
    Load MIMIC-III vital signs into unified schema records.

    Parameters
    ----------
    root          : folder containing PATIENTS.csv, ADMISSIONS.csv,
                    ICUSTAYS.csv, CHARTEVENTS.csv (compressed OK)
    max_patients  : cap on number of ICU patients loaded (RAM guard)
    chunk_size    : rows per chunk when streaming CHARTEVENTS

    Returns
    -------
    List of unified-schema sample dicts
    """
    root = Path(root)

    # ── Load small tables ─────────────────────────────────────────────────
    patients   = _read_csv(_find_csv(root, "PATIENTS"),
                           usecols=["SUBJECT_ID", "GENDER", "DOB", "EXPIRE_FLAG"])
    admissions = _read_csv(_find_csv(root, "ADMISSIONS"),
                           usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME",
                                    "HOSPITAL_EXPIRE_FLAG"])
    icustays   = _read_csv(_find_csv(root, "ICUSTAYS"),
                           usecols=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID",
                                    "INTIME", "OUTTIME", "LOS"])

    # Limit patients
    top_subjects = icustays["SUBJECT_ID"].drop_duplicates().head(max_patients).tolist()
    logger.info(f"MIMIC-III: loading {len(top_subjects)} patients")

    # Build patient profile lookup
    patients = patients[patients["SUBJECT_ID"].isin(top_subjects)].set_index("SUBJECT_ID")

    # Parse ICUSTAYS INTIME for joining
    icustays["INTIME"] = pd.to_datetime(icustays["INTIME"])
    stay_lookup = (icustays[icustays["SUBJECT_ID"].isin(top_subjects)]
                   .set_index("ICUSTAY_ID"))

    # ── Stream CHARTEVENTS ────────────────────────────────────────────────
    chart_path = _find_csv(root, "CHARTEVENTS")
    logger.info(f"Streaming {chart_path.name} in chunks of {chunk_size:,} rows …")

    needed_cols = ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID",
                   "ITEMID", "CHARTTIME", "VALUENUM", "WARNING"]

    rows: List[Dict] = []
    for chunk in pd.read_csv(chart_path, chunksize=chunk_size,
                             usecols=needed_cols, low_memory=False):
        sub = chunk[
            chunk["SUBJECT_ID"].isin(top_subjects) &
            chunk["ITEMID"].isin(_ALL_ITEM_IDS) &
            (chunk["WARNING"] != 1)           # skip flagged values
        ].copy()
        if sub.empty:
            continue
        sub["SIGNAL"] = sub["ITEMID"].map(_ITEMID_TO_SIGNAL)
        # Convert °F → °C
        mask_f = sub["ITEMID"].isin(_TEMP_F_IDS)
        sub.loc[mask_f, "VALUENUM"] = sub.loc[mask_f, "VALUENUM"].apply(_F_TO_C)
        rows.append(sub)

    if not rows:
        logger.warning("MIMIC-III: no CHARTEVENTS rows matched — check ITEMID list")
        return []

    events = pd.concat(rows, ignore_index=True)
    events["CHARTTIME"] = pd.to_datetime(events["CHARTTIME"])
    events = events.dropna(subset=["VALUENUM", "ICUSTAY_ID"])
    events["ICUSTAY_ID"] = events["ICUSTAY_ID"].astype(int)
    logger.info(f"MIMIC-III: {len(events):,} usable chart events")

    # ── Pivot to wide format (one row = one timestamp × icustay) ──────────
    events_sorted = events.sort_values(["ICUSTAY_ID", "CHARTTIME"])

    records: List[Dict[str, Any]] = []
    for icustay_id, grp in events_sorted.groupby("ICUSTAY_ID"):
        subject_id = int(grp["SUBJECT_ID"].iloc[0])
        stay = stay_lookup.loc[icustay_id] if icustay_id in stay_lookup.index else None

        # Patient profile
        if subject_id in patients.index:
            pat = patients.loc[subject_id]
            gender = 1 if str(pat.get("GENDER","M")).upper().startswith("M") else 0
            expire = int(pat.get("EXPIRE_FLAG", 0))
        else:
            gender, expire = 0, 0

        # Pivot each signal independently, then merge on time
        pivot = grp.pivot_table(index="CHARTTIME", columns="SIGNAL",
                                values="VALUENUM", aggfunc="mean")

        for ts, row_vals in pivot.iterrows():
            # Build canonical signals dict
            sigs = {
                "ecg":         None,
                "ppg":         None,
                "respiration": row_vals.get("respiration", np.nan),
                "temperature": row_vals.get("temperature", np.nan),
                "heart_rate":  row_vals.get("heart_rate", np.nan),
                "spo2":        row_vals.get("spo2", np.nan),
                "acc_x":       None,
                "acc_y":       None,
                "acc_z":       None,
                "bp_systolic": row_vals.get("bp_systolic", np.nan),
                "bp_diastolic":row_vals.get("bp_diastolic", np.nan),
            }
            # Replace NaN with None for consistency
            sigs = {k: (None if (v is not None and isinstance(v, float) and np.isnan(v))
                        else v)
                    for k, v in sigs.items()}

            # Crude deterioration label: in-hospital death as proxy
            det = expire

            intime = stay["INTIME"] if stay is not None else ts
            elapsed = (ts - intime).total_seconds() if stay is not None else 0.0

            records.append({
                "dataset_name": "mimic3",
                "patient_id":   str(subject_id),
                "session_id":   str(icustay_id),
                "timestamp":    elapsed,
                "signals":      sigs,
                "profile": {
                    "age":         None,
                    "sex":         gender,
                    "baseline_hr": None,
                    "risk_score":  float(expire),
                    "dataset_id":  2,
                },
                "label":         expire,
                "deterioration": det,
            })

    logger.info(f"MIMIC-III: {len(records):,} unified records created")
    return records
