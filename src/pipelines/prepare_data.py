# src/pipelines/prepare_data.py
"""
Phase 1 Pipeline: Data Preparation
====================================
Reads real physiological datasets from local disk, preprocesses them,
creates sliding windows, extracts features, splits by subject, normalises,
and saves all artefacts for the downstream training pipelines.

Config is loaded through the validated PreprocessingConfig schema —
no raw dict access, no KeyErrors.

Run:
    python -m src.pipelines.prepare_data
    python -m src.pipelines.prepare_data --datasets wesad ppg_dalia
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

# Project root on sys.path so imports work from any CWD
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.config import get_config
from src.utils.logger import logger, setup_logger
from src.utils.io import save_npz, save_pickle, save_json

from src.loaders import load_wesad, load_ppg_dalia, load_mimic3, load_vitaldb
from src.preprocessing.clean_signals import records_to_dataframe, clean_dataframe
from src.preprocessing.windowing import create_windows, subject_split, DEFAULT_SIGNAL_COLS
from src.preprocessing.normalization import normalize_splits
from src.features.feature_engineering import extract_batch_features, build_sequences


def run(datasets: Optional[List[str]] = None) -> dict:
    """
    Run the full data preparation pipeline.

    Parameters
    ----------
    datasets : subset of ["wesad", "ppg_dalia", "mimic3", "vitaldb"].
               None loads all datasets whose paths are configured.

    Returns
    -------
    summary dict written to outputs/processed/data_summary.json
    """
    cfg = get_config()
    out = cfg.get_output_dir("processed_data")
    setup_logger(cfg.get_output_dir("base") / "prepare_data.log")

    # ── Read validated preprocessing config (dot-access, never KeyError) ──
    pre = cfg.preproc                    # PreprocessingConfig (validated schema)

    target_fs   = pre.signals.target_fs
    window_size = pre.windowing.window_size
    stride      = pre.windowing.stride
    min_valid   = pre.windowing.min_valid_ratio
    norm_method = pre.normalization.method
    seed        = pre.random_seed
    tr_frac     = pre.split.train
    va_frac     = pre.split.val

    logger.info(
        f"Preprocessing config: target_fs={target_fs} Hz | "
        f"window={window_size} stride={stride} | "
        f"norm={norm_method} | seed={seed}"
    )

    # ── 1. Load datasets ──────────────────────────────────────────────────
    ds_cfg  = cfg.paths["datasets"]
    records = []
    enabled = datasets or ["wesad", "ppg_dalia", "mimic3", "vitaldb"]

    if "wesad" in enabled:
        try:
            root  = Path(ds_cfg["wesad"]["root"])
            subjs = ds_cfg["wesad"].get("subjects")
            records += load_wesad(root, subjects=subjs, target_fs=target_fs)
        except FileNotFoundError as e:
            logger.warning(f"WESAD skipped: {e}")

    if "ppg_dalia" in enabled:
        try:
            root  = Path(ds_cfg["ppg_dalia"]["root"])
            subjs = ds_cfg["ppg_dalia"].get("subjects")
            records += load_ppg_dalia(root, subjects=subjs, target_fs=target_fs)
        except FileNotFoundError as e:
            logger.warning(f"PPG-DaLiA skipped: {e}")

    if "mimic3" in enabled:
        try:
            root  = Path(ds_cfg["mimic3"]["root"])
            max_p = ds_cfg["mimic3"].get("max_patients", 500)
            chunk = ds_cfg["mimic3"].get("chunk_size", 100_000)
            records += load_mimic3(root, max_patients=max_p, chunk_size=chunk)
        except FileNotFoundError as e:
            logger.warning(f"MIMIC-III skipped: {e}")

    if "vitaldb" in enabled:
        try:
            root  = Path(ds_cfg["vitaldb"]["root"])
            max_c = ds_cfg["vitaldb"].get("max_cases", 200)
            records += load_vitaldb(root, max_cases=max_c)
        except FileNotFoundError as e:
            logger.warning(f"VitalDB skipped: {e}")

    if not records:
        logger.error(
            "No data loaded! Check dataset paths in configs/paths.yaml. "
            "At least one dataset root must be reachable."
        )
        sys.exit(1)

    logger.info(f"Total records loaded: {len(records):,}")

    # ── 2. Convert to DataFrame and clean ─────────────────────────────────
    df = records_to_dataframe(records)

    # Use signal columns present in both config and the loaded data
    configured_cols = pre.signals.signal_columns
    signal_cols     = [c for c in configured_cols if c in df.columns]
    if not signal_cols:
        # Fallback to any DEFAULT columns found in the data
        signal_cols = [c for c in DEFAULT_SIGNAL_COLS if c in df.columns]
    logger.info(f"Signal columns used: {signal_cols}")

    df = clean_dataframe(df, signal_cols=signal_cols)

    df.to_parquet(out / "cleaned_data.parquet", index=False)
    logger.info(f"Cleaned DataFrame saved ({len(df):,} rows)")

    # ── 3. Sliding-window segmentation ────────────────────────────────────
    X, y, meta = create_windows(
        df,
        signal_cols=signal_cols,
        window_size=window_size,
        stride=stride,
        min_valid_ratio=min_valid,
    )
    if len(X) == 0:
        logger.error(
            "No windows created. The data may be too short or too sparse. "
            "Try reducing windowing.window_size or windowing.min_valid_ratio "
            "in configs/preprocessing.yaml."
        )
        sys.exit(1)

    # ── 4. Subject-level split (no data leakage) ──────────────────────────
    (X_tr, y_tr, m_tr), (X_va, y_va, m_va), (X_te, y_te, m_te) = subject_split(
        X, y, meta,
        train_frac=tr_frac,
        val_frac=va_frac,
        seed=seed,
    )

    # ── 5. Normalisation (fit on train only) ──────────────────────────────
    n_tr, W, C = X_tr.shape
    X_tr_n, X_va_n, X_te_n = normalize_splits(
        X_tr.reshape(n_tr,      -1),
        X_va.reshape(len(X_va), -1),
        X_te.reshape(len(X_te), -1),
        method=norm_method,
        save_path=out / "scaler.pkl",
    )
    X_tr = X_tr_n.reshape(n_tr,      W, C).astype(np.float32)
    X_va = X_va_n.reshape(len(X_va), W, C).astype(np.float32)
    X_te = X_te_n.reshape(len(X_te), W, C).astype(np.float32)

    # ── 6. Feature extraction ─────────────────────────────────────────────
    F_tr = extract_batch_features(X_tr)
    F_va = extract_batch_features(X_va)
    F_te = extract_batch_features(X_te)

    # ── 7. LSTM sequence construction ────────────────────────────────────
    seq_len = cfg.model["temporal_model"]["seq_len"]

    def _aligned_sequences(feat_arr: np.ndarray, label_arr: np.ndarray, sl: int):
        """Build (X_in, X_target, y) with correct temporal alignment."""
        N, D = feat_arr.shape
        if N <= sl:
            return (
                np.empty((0, sl, D), dtype=np.float32),
                np.empty((0, D),     dtype=np.float32),
                np.empty(0,          dtype=np.float32),
            )
        xs, xt, yl = [], [], []
        for i in range(N - sl):
            xs.append(feat_arr[i:i + sl])
            xt.append(feat_arr[i + sl])
            yl.append(label_arr[i + sl])
        return (
            np.stack(xs).astype(np.float32),
            np.stack(xt).astype(np.float32),
            np.array(yl, dtype=np.float32),
        )

    Xs_tr, Xt_tr, Yl_tr = _aligned_sequences(F_tr, y_tr, seq_len)
    Xs_va, Xt_va, Yl_va = _aligned_sequences(F_va, y_va, seq_len)
    Xs_te, Xt_te, Yl_te = _aligned_sequences(F_te, y_te, seq_len)

    # ── 8. Save all artefacts ─────────────────────────────────────────────
    save_npz(out / "windows_train.npz",   X=X_tr, y=y_tr)
    save_npz(out / "windows_val.npz",     X=X_va, y=y_va)
    save_npz(out / "windows_test.npz",    X=X_te, y=y_te)
    save_npz(out / "features_train.npz",  F=F_tr, y=y_tr)
    save_npz(out / "features_val.npz",    F=F_va, y=y_va)
    save_npz(out / "features_test.npz",   F=F_te, y=y_te)
    save_npz(out / "sequences_train.npz", X=Xs_tr, Xt=Xt_tr, y=Yl_tr)
    save_npz(out / "sequences_val.npz",   X=Xs_va, Xt=Xt_va, y=Yl_va)
    save_npz(out / "sequences_test.npz",  X=Xs_te, Xt=Xt_te, y=Yl_te)
    save_pickle(out / "meta_train.pkl", m_tr)
    save_pickle(out / "meta_val.pkl",   m_va)
    save_pickle(out / "meta_test.pkl",  m_te)

    summary = {
        "windows":   {"train": len(X_tr),  "val": len(X_va),  "test": len(X_te)},
        "sequences": {"train": len(Xs_tr), "val": len(Xs_va), "test": len(Xs_te)},
        "feature_dim":  int(F_tr.shape[1]),
        "signal_cols":  signal_cols,
        "window_size":  window_size,
        "stride":       stride,
        "n_channels":   int(C),
        "target_fs":    target_fs,
        "norm_method":  norm_method,
        "seq_len":      seq_len,
        "deterioration_rate": {
            "train": float(y_tr.mean()),
            "val":   float(y_va.mean()),
            "test":  float(y_te.mean()),
        },
    }
    save_json(out / "data_summary.json", summary)
    logger.info(f"Data preparation complete:\n{summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare patient deterioration dataset"
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Subset of datasets to load: wesad ppg_dalia mimic3 vitaldb",
    )
    args = parser.parse_args()
    run(datasets=args.datasets)
