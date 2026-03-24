# src/utils/io.py
"""Serialisation helpers — save/load numpy arrays, dicts, and dataframes."""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import logger


# ── numpy / pickle ────────────────────────────────────────────────────────────

def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    logger.debug(f"Saved npz → {p}")


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NPZ not found: {p}")
    data = np.load(p, allow_pickle=True)
    return {k: data[k] for k in data.files}


def save_pickle(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    logger.debug(f"Saved pickle → {p}")


def load_pickle(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pickle not found: {p}")
    with open(p, "rb") as f:
        return pickle.load(f)


# ── CSV / Parquet ─────────────────────────────────────────────────────────────

def save_df(df: pd.DataFrame, path: str | Path, fmt: str = "parquet") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(p, index=False)
    else:
        df.to_csv(p, index=False)
    logger.debug(f"Saved DataFrame ({len(df)} rows) → {p}")


def load_df(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DataFrame file not found: {p}")
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


# ── JSON metrics ──────────────────────────────────────────────────────────────

def save_json(path: str | Path, obj: Any) -> None:
    import json
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    logger.debug(f"Saved JSON → {p}")


def load_json(path: str | Path) -> Any:
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
