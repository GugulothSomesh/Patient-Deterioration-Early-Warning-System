# src/pipelines/train_temporal.py
"""
Phase 2 Pipeline: Train Temporal Predictor (LSTM/GRU)
========================================================
Loads preprocessed sequence data, trains the model,
saves checkpoints and validation metrics.

Run:
    python -m src.pipelines.train_temporal
"""

from __future__ import annotations
import sys
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import get_config
from src.utils.logger import logger, setup_logger
from src.utils.io import load_npz, save_json, load_json
from src.models.lstm_predictor import build_model, EarlyStopping
from src.evaluation.metrics import regression_metrics, deterioration_clf_metrics


def run():
    cfg     = get_config()
    m_cfg   = dict(cfg.model["temporal_model"])
    out_ckpt = cfg.get_output_dir("checkpoints")
    out_met  = cfg.get_output_dir("metrics")
    proc_dir = cfg.get_output_dir("processed_data")
    setup_logger(cfg.get_output_dir("base") / "train_temporal.log")

    # ── Load data summary to get feature_dim ─────────────────────────────
    summary_path = proc_dir / "data_summary.json"
    if not summary_path.exists():
        logger.error("data_summary.json not found — run prepare_data.py first")
        sys.exit(1)
    summary    = load_json(summary_path)
    feat_dim   = summary["feature_dim"]
    n_channels = summary["n_channels"]

    # Update model config input/output sizes from actual data
    m_cfg["input_size"]  = feat_dim
    m_cfg["output_size"] = feat_dim

    device = torch.device(m_cfg.get("device", "cpu"))
    seed   = cfg.preproc.random_seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Load sequences ────────────────────────────────────────────────────
    logger.info("Loading sequence data …")
    tr  = load_npz(proc_dir / "sequences_train.npz")
    va  = load_npz(proc_dir / "sequences_val.npz")
    te  = load_npz(proc_dir / "sequences_test.npz")
    F_tr = load_npz(proc_dir / "features_train.npz")

    Xs_tr, ys_tr = tr["X"].astype(np.float32), tr["y"].astype(np.float32)
    Xs_va, ys_va = va["X"].astype(np.float32), va["y"].astype(np.float32)
    Xs_te, ys_te = te["X"].astype(np.float32), te["y"].astype(np.float32)

    if len(Xs_tr) == 0:
        logger.error("No sequences available for training. "
                     "Check windowing and seq_len settings.")
        sys.exit(1)

    # ── Target: predict next feature vector (shifted by 1) ───────────────
    # Xs shape: (N, seq_len, feat_dim)  — use last step's feature as target
    # Target = feature vector of the NEXT window (shifted by 1 in feature array)
    feat_arr_tr = load_npz(proc_dir / "features_train.npz")["F"].astype(np.float32)
    feat_arr_va = load_npz(proc_dir / "features_val.npz")["F"].astype(np.float32)
    feat_arr_te = load_npz(proc_dir / "features_test.npz")["F"].astype(np.float32)
    seq_len = m_cfg.get("seq_len", 10)

    # For each sequence of length seq_len starting at i, target = feat[i + seq_len]
    def _make_targets(feat_arr, seq_len):
        N = len(feat_arr)
        if N <= seq_len:
            return np.zeros((0, feat_arr.shape[1]), dtype=np.float32)
        return feat_arr[seq_len:].astype(np.float32)  # aligned with Xs[:-1]... handled below

    # Re-build sequences from feature arrays with proper alignment
    def _build_aligned(feat_arr, label_arr, seq_len):
        N, D = feat_arr.shape
        xs, xt, yl = [], [], []
        for i in range(N - seq_len):
            xs.append(feat_arr[i:i + seq_len])          # input sequence
            xt.append(feat_arr[i + seq_len])             # regression target
            yl.append(label_arr[i + seq_len])            # classification target
        if not xs:
            return (np.empty((0, seq_len, D), dtype=np.float32),
                    np.empty((0, D), dtype=np.float32),
                    np.empty(0, dtype=np.float32))
        return (np.stack(xs).astype(np.float32),
                np.stack(xt).astype(np.float32),
                np.array(yl, dtype=np.float32))

    fa_tr = load_npz(proc_dir / "features_train.npz")
    fa_va = load_npz(proc_dir / "features_val.npz")
    fa_te = load_npz(proc_dir / "features_test.npz")

    Xin_tr, Xt_tr, Yl_tr = _build_aligned(fa_tr["F"], fa_tr["y"], seq_len)
    Xin_va, Xt_va, Yl_va = _build_aligned(fa_va["F"], fa_va["y"], seq_len)
    Xin_te, Xt_te, Yl_te = _build_aligned(fa_te["F"], fa_te["y"], seq_len)

    if len(Xin_tr) == 0:
        logger.error("No aligned sequences. Increase data or reduce seq_len.")
        sys.exit(1)

    # ── DataLoaders ───────────────────────────────────────────────────────
    batch_size = m_cfg["batch_size"]

    def _loader(Xin, Xt, Yl, shuffle=True):
        ds = TensorDataset(
            torch.from_numpy(Xin),
            torch.from_numpy(Xt),
            torch.from_numpy(Yl),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=False)

    train_loader = _loader(Xin_tr, Xt_tr, Yl_tr, shuffle=True)
    val_loader   = _loader(Xin_va, Xt_va, Yl_va, shuffle=False)
    test_loader  = _loader(Xin_te, Xt_te, Yl_te, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(m_cfg).to(device)
    logger.info(f"Model: {m_cfg['type']} | params={sum(p.numel() for p in model.parameters()):,}")

    regression_loss = nn.MSELoss()
    clf_loss        = nn.BCELoss()
    optimizer       = torch.optim.Adam(model.parameters(), lr=m_cfg["learning_rate"])
    scheduler       = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, patience=3, factor=0.5, verbose=True)
    early_stop      = EarlyStopping(patience=m_cfg["patience"])

    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(1, m_cfg["max_epochs"] + 1):
        model.train()
        train_loss = 0.0
        for Xb, Xtb, Ylb in train_loader:
            Xb, Xtb, Ylb = Xb.to(device), Xtb.to(device), Ylb.to(device)
            feat_pred, det_prob = model(Xb)
            loss_r = regression_loss(feat_pred, Xtb)
            loss_c = clf_loss(det_prob.squeeze(1), Ylb)
            loss   = loss_r + 0.5 * loss_c
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), m_cfg["grad_clip"])
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validation ────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        all_yt, all_yp = [], []
        with torch.no_grad():
            for Xb, Xtb, Ylb in val_loader:
                Xb, Xtb, Ylb = Xb.to(device), Xtb.to(device), Ylb.to(device)
                fp, dp = model(Xb)
                loss_r = regression_loss(fp, Xtb)
                loss_c = clf_loss(dp.squeeze(1), Ylb)
                val_loss += (loss_r + 0.5 * loss_c).item()
                all_yt.append(Ylb.cpu().numpy())
                all_yp.append(dp.squeeze(1).cpu().numpy())
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        yt = np.concatenate(all_yt)
        yp = np.concatenate(all_yp)
        clf_m = deterioration_clf_metrics(yt.astype(int), yp)
        val_f1 = clf_m["f1"]

        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_f1"].append(round(val_f1, 4))

        logger.info(f"Epoch {epoch:3d}/{m_cfg['max_epochs']} | "
                    f"train={train_loss:.5f} val={val_loss:.5f} f1={val_f1:.4f}")

        if early_stop.step(val_loss, model):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # Restore best weights
    early_stop.restore_best(model)

    # ── Save checkpoint ───────────────────────────────────────────────────
    ckpt_path = out_ckpt / "temporal_model_best.pt"
    torch.save({
        "model_state": model.state_dict(),
        "model_cfg":   m_cfg,
        "feat_dim":    feat_dim,
        "n_channels":  n_channels,
    }, ckpt_path)
    logger.info(f"Best model saved → {ckpt_path}")

    # ── Test evaluation ───────────────────────────────────────────────────
    model.eval()
    all_yt, all_yp, all_fp, all_ft = [], [], [], []
    with torch.no_grad():
        for Xb, Xtb, Ylb in test_loader:
            Xb, Xtb, Ylb = Xb.to(device), Xtb.to(device), Ylb.to(device)
            fp, dp = model(Xb)
            all_yt.append(Ylb.cpu().numpy())
            all_yp.append(dp.squeeze(1).cpu().numpy())
            all_fp.append(fp.cpu().numpy())
            all_ft.append(Xtb.cpu().numpy())

    yt   = np.concatenate(all_yt)
    yp   = np.concatenate(all_yp)
    fp_c = np.concatenate(all_fp)
    ft_c = np.concatenate(all_ft)

    test_metrics = {
        "regression":     regression_metrics(ft_c.flatten(), fp_c.flatten()),
        "classification": deterioration_clf_metrics(yt.astype(int), yp),
        "training_history": history,
    }
    save_json(out_met / "temporal_model_metrics.json", test_metrics)
    logger.info(f"Test metrics: {test_metrics['classification']}")
    return test_metrics


if __name__ == "__main__":
    run()
