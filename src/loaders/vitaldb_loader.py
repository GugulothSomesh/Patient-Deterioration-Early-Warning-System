# src/loaders/vitaldb_loader.py
"""
VitalDB Dataset Loader
======================
Dataset: VitalDB — Large-scale Surgical Patient Monitoring
Source : https://vitaldb.net/dataset/

Supports THREE layout styles (auto-detected):

Layout A — vitaldb Python package .vital binary files
  D:/Datasets/VitalDB/
      00001.vital
      00002.vital
      ...

Layout B — Pre-exported CSV per case
  D:/Datasets/VitalDB/cases/
      00001.csv
      00002.csv
      ...
  D:/Datasets/VitalDB/cases.csv   (optional metadata)

Layout C — Single merged CSV export
  D:/Datasets/VitalDB/
      vitaldb_export.csv          (columns: caseid, time, track_name, value)

The loader tries A → B → C in order.

Signals extracted (where present)
──────────────────────────────────
  SNUADC/ECG_II      → ecg
  SNUADC/PLETH       → ppg
  SNUADC/RESP        → respiration
  Solar8000/BT       → temperature
  Solar8000/SPO2     → spo2
  Solar8000/HR       → heart_rate
  Solar8000/NIBP_SBP → bp_systolic
  Solar8000/NIBP_DBP → bp_diastolic
  SNUADC/ABP_SBP     → bp_systolic   (arterial)
  BIS/BIS            → bis (ignored in downstream but loaded)
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from src.utils.logger import logger


# ── Signal name → canonical key ───────────────────────────────────────────────
_TRACK_MAP: Dict[str, str] = {
    "SNUADC/ECG_II":      "ecg",
    "SNUADC/PLETH":       "ppg",
    "SNUADC/RESP":        "respiration",
    "Solar8000/BT":       "temperature",
    "Solar8000/SPO2":     "spo2",
    "Solar8000/HR":       "heart_rate",
    "Solar8000/NIBP_SBP": "bp_systolic",
    "Solar8000/NIBP_DBP": "bp_diastolic",
    "SNUADC/ABP_SBP":     "bp_systolic",
    "SNUADC/ABP_DBP":     "bp_diastolic",
}

_BLANK_SIGNALS = {
    "ecg": None, "ppg": None, "respiration": None,
    "temperature": None, "spo2": None, "heart_rate": None,
    "acc_x": None, "acc_y": None, "acc_z": None,
    "bp_systolic": None, "bp_diastolic": None,
}


def _make_record(case_id: str, t: float, sigs: dict,
                 profile: dict, det: int) -> Dict[str, Any]:
    return {
        "dataset_name": "vitaldb",
        "patient_id":   case_id,
        "session_id":   case_id,
        "timestamp":    float(t),
        "signals":      {**_BLANK_SIGNALS, **sigs},
        "profile":      profile,
        "label":        det,
        "deterioration": det,
    }


# ── Layout A: vitaldb Python package ─────────────────────────────────────────

def _try_load_vital_files(root: Path, max_cases: int) -> Optional[List[Dict[str, Any]]]:
    vital_files = sorted(root.glob("*.vital"))[:max_cases]
    if not vital_files:
        return None
    try:
        import vitaldb
    except ImportError:
        logger.warning("vitaldb package not installed; skipping .vital files. "
                       "Run: pip install vitaldb")
        return None

    records: List[Dict[str, Any]] = []
    for vf in vital_files:
        case_id = vf.stem
        logger.info(f"  VitalDB: reading {vf.name}")
        try:
            vf_obj = vitaldb.VitalFile(str(vf))
            track_names = list(_TRACK_MAP.keys())
            data = vf_obj.to_pandas(track_names, interval=1.0)  # 1-second epochs
            if data is None or data.empty:
                continue
            data.rename(columns=_TRACK_MAP, inplace=True)
            data = data.rename(columns={c: c for c in data.columns})

            profile = {"age": None, "sex": None, "baseline_hr": None,
                       "risk_score": 0.0, "dataset_id": 3}

            for _, row in data.iterrows():
                sigs = {k: (None if (isinstance(v, float) and np.isnan(v)) else float(v))
                        for k, v in row.items() if k != "Time" and k in _BLANK_SIGNALS}
                records.append(_make_record(case_id, row.get("Time", 0), sigs, profile, 0))
        except Exception as exc:
            logger.error(f"VitalDB: error reading {vf.name}: {exc}")
    return records if records else None


# ── Layout B: per-case CSV files ──────────────────────────────────────────────

def _try_load_case_csvs(root: Path, max_cases: int) -> Optional[List[Dict[str, Any]]]:
    case_dir = root / "cases"
    if not case_dir.is_dir():
        return None
    csv_files = sorted(case_dir.glob("*.csv"))[:max_cases]
    if not csv_files:
        return None

    # Load optional metadata
    meta: Dict[str, dict] = {}
    meta_path = root / "cases.csv"
    if meta_path.exists():
        mdf = pd.read_csv(meta_path, low_memory=False)
        for _, row in mdf.iterrows():
            cid = str(row.get("caseid", row.get("case_id", ""))).zfill(5)
            meta[cid] = row.to_dict()

    records: List[Dict[str, Any]] = []
    for cf in csv_files:
        case_id = cf.stem
        logger.info(f"  VitalDB case CSV: {cf.name}")
        try:
            df = pd.read_csv(cf, low_memory=False)
            # Expected columns: time, <track_name>, …
            # Rename tracks to canonical names
            df.rename(columns={c: _TRACK_MAP[c] for c in df.columns
                                if c in _TRACK_MAP}, inplace=True)
            if "time" not in df.columns and "Time" in df.columns:
                df.rename(columns={"Time": "time"}, inplace=True)

            m = meta.get(case_id, {})
            profile = {
                "age":         m.get("age"),
                "sex":         1 if str(m.get("sex","")).upper().startswith("M") else 0,
                "baseline_hr": None,
                "risk_score":  0.0,
                "dataset_id":  3,
            }
            for _, row in df.iterrows():
                sigs = {k: (None if (isinstance(v, float) and np.isnan(v)) else float(v))
                        for k, v in row.items()
                        if k != "time" and k in _BLANK_SIGNALS}
                records.append(_make_record(case_id, row.get("time", 0),
                                            sigs, profile, 0))
        except Exception as exc:
            logger.error(f"VitalDB: error reading {cf.name}: {exc}")
    return records if records else None


# ── Layout C: single merged CSV ───────────────────────────────────────────────

def _try_load_merged_csv(root: Path, max_cases: int) -> Optional[List[Dict[str, Any]]]:
    for name in ["vitaldb_export.csv", "vitaldb.csv", "export.csv"]:
        merged = root / name
        if merged.exists():
            break
    else:
        return None

    logger.info(f"  VitalDB: loading merged CSV {merged.name}")
    df = pd.read_csv(merged, low_memory=False)
    required = {"caseid", "time", "track_name", "value"}
    if not required.issubset(df.columns):
        logger.warning(f"Merged CSV missing columns; expected {required}, got {set(df.columns)}")
        return None

    df = df[df["track_name"].isin(_TRACK_MAP)]
    df["signal"] = df["track_name"].map(_TRACK_MAP)
    case_ids = df["caseid"].unique()[:max_cases]
    df = df[df["caseid"].isin(case_ids)]

    records: List[Dict[str, Any]] = []
    for case_id, grp in df.groupby("caseid"):
        case_id_str = str(case_id).zfill(5)
        pivot = grp.pivot_table(index="time", columns="signal",
                                values="value", aggfunc="mean")
        profile = {"age": None, "sex": None, "baseline_hr": None,
                   "risk_score": 0.0, "dataset_id": 3}
        for t, row in pivot.iterrows():
            sigs = {k: (None if (isinstance(v, float) and np.isnan(v)) else float(v))
                    for k, v in row.items()}
            records.append(_make_record(case_id_str, t, sigs, profile, 0))
    return records if records else None


# ── Public API ────────────────────────────────────────────────────────────────

def load_vitaldb(root: str | Path,
                 max_cases: int = 200) -> List[Dict[str, Any]]:
    """
    Load VitalDB data from `root`, trying each layout in order.

    Returns
    -------
    List of unified schema sample dicts
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"VitalDB root not found: {root}")

    for loader_fn, name in [
        (_try_load_vital_files, "Layout A (.vital)"),
        (_try_load_case_csvs,   "Layout B (case CSVs)"),
        (_try_load_merged_csv,  "Layout C (merged CSV)"),
    ]:
        logger.info(f"VitalDB: trying {name} …")
        result = loader_fn(root, max_cases)
        if result is not None:
            logger.info(f"VitalDB: loaded {len(result):,} records via {name}")
            return result

    logger.error(
        "VitalDB: no supported data layout found in "
        f"{root}. See loader docstring for expected structure."
    )
    return []
