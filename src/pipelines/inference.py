# src/pipelines/inference.py
"""
Inference Pipeline
==================
Loads a patient session from disk, runs the full pipeline,
and returns structured results for the dashboard.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import get_config
from src.utils.logger import logger
from src.utils.io import load_npz, load_pickle, load_json
from src.models.lstm_predictor import build_model
from src.models.state_builder import StateBuilder
from src.rl.dqn_agent import DQNAgent
from src.features.feature_engineering import (
    extract_statistical_features, build_profile_vector
)
from src.preprocessing.normalization import load_scaler_and_transform


ALERT_NAMES = ["No Alert", "Low Alert", "Medium Alert", "High Alert", "Critical Alert"]
ALERT_COLORS = ["#6c757d", "#0dcaf0", "#ffc107", "#fd7e14", "#dc3545"]


def load_components(
    cfg_override: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Load and return all inference components:
    - state_builder (LSTM predictor wrapper)
    - dqn_agent
    - scaler
    - data_summary
    """
    cfg      = get_config()
    proc_dir = cfg.get_output_dir("processed_data")
    ckpt_dir = cfg.get_output_dir("checkpoints")

    m_cfg  = dict(cfg.model["temporal_model"])
    rl_cfg = dict(cfg.rl)

    # ── Data summary ──────────────────────────────────────────────────────
    summary_path = proc_dir / "data_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "data_summary.json not found. Run prepare_data.py first."
        )
    summary    = load_json(summary_path)
    feat_dim   = summary["feature_dim"]
    n_channels = summary["n_channels"]

    m_cfg["input_size"]  = feat_dim
    m_cfg["output_size"] = feat_dim

    # ── LSTM predictor ────────────────────────────────────────────────────
    ckpt_path = ckpt_dir / "temporal_model_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Temporal model not found: {ckpt_path}. Run train_temporal.py first."
        )
    ckpt      = torch.load(ckpt_path, map_location="cpu")
    predictor = build_model(m_cfg)
    predictor.load_state_dict(ckpt["model_state"])
    predictor.eval()

    state_builder = StateBuilder(
        predictor=predictor,
        n_signal_channels=n_channels,
        seq_len=m_cfg.get("seq_len", 10),
        profile_dim=cfg.model["state_builder"]["profile_dim"],
        device="cpu",
    )

    # ── DQN agent ─────────────────────────────────────────────────────────
    n_actions   = rl_cfg.get("environment", {}).get("n_actions", 5)
    dqn_ckpt    = ckpt_dir / "dqn_final.pt"
    agent = DQNAgent(
        state_dim=state_builder.state_size,
        n_actions=n_actions,
        cfg=rl_cfg,
        device="cpu",
    )
    if dqn_ckpt.exists():
        agent.load(str(dqn_ckpt))
    else:
        logger.warning("DQN checkpoint not found — using random policy. "
                       "Run train_end_to_end.py first.")

    # ── Scaler ────────────────────────────────────────────────────────────
    scaler_path = proc_dir / "scaler.pkl"
    scaler = load_pickle(scaler_path) if scaler_path.exists() else None

    return {
        "state_builder":  state_builder,
        "agent":          agent,
        "scaler":         scaler,
        "summary":        summary,
        "n_channels":     n_channels,
        "feat_dim":       feat_dim,
        "n_actions":      n_actions,
    }


def run_inference_on_session(
    windows:       np.ndarray,      # (T, W, C) — normalised windows
    labels:        np.ndarray,      # (T,)       — ground truth
    meta:          Dict[str, Any],  # single session meta dict
    components:    Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run full inference on a single patient session.

    Returns dict with per-step actions, det_probs, states, etc.
    """
    state_builder = components["state_builder"]
    agent         = components["agent"]
    seq_len       = state_builder.seq_len

    actions, det_probs, states = [], [], []

    for t in range(len(windows)):
        start      = max(0, t - seq_len + 1)
        window_seq = windows[start:t + 1]

        # Pad if needed
        if len(window_seq) < seq_len:
            pad = np.zeros(
                (seq_len - len(window_seq), *windows.shape[1:]), dtype=np.float32
            )
            window_seq = np.concatenate([pad, window_seq], axis=0)

        state = state_builder.build(window_seq, meta)

        # Get det_prob from LSTM
        seq_feats = np.stack([
            extract_statistical_features(window_seq[i])
            for i in range(len(window_seq))
        ], axis=0)[np.newaxis]  # (1, seq_len, F)
        with torch.no_grad():
            _, dp = state_builder.predictor(torch.from_numpy(seq_feats).float())
        det_prob = float(dp.squeeze().item())

        action = agent.select_action(state, greedy=True)
        actions.append(action)
        det_probs.append(det_prob)
        states.append(state)

    actions   = np.array(actions, dtype=np.int32)
    det_probs = np.array(det_probs, dtype=np.float32)
    states    = np.stack(states, axis=0)

    return {
        "actions":        actions,
        "det_probs":      det_probs,
        "states":         states,
        "labels":         labels,
        "timestamps":     np.arange(len(actions), dtype=float),
        "alert_names":    [ALERT_NAMES[a] for a in actions],
        "alert_colors":   [ALERT_COLORS[a] for a in actions],
        "patient_id":     meta.get("patient_id", "unknown"),
        "session_id":     meta.get("session_id", "unknown"),
        "dataset_name":   meta.get("dataset_name", "unknown"),
    }
