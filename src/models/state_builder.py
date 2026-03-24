# src/models/state_builder.py
"""
Personalised State Builder
==========================
Combines current physiological features, LSTM-predicted features,
and the patient profile vector into a single RL state vector.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch

from src.models.lstm_predictor import TemporalPredictor, build_model
from src.features.feature_engineering import (
    extract_statistical_features,
    build_profile_vector,
    FEATURES_PER_CHANNEL,
)
from src.utils.logger import logger


class StateBuilder:
    """
    Wraps the LSTM predictor and combines all components into an RL state.

    Usage
    -----
    builder = StateBuilder(model, n_signal_channels=9, profile_dim=5)
    state   = builder.build(window_seq, meta)   # window_seq: (seq_len, W, C)
    """

    def __init__(
        self,
        predictor:          TemporalPredictor,
        n_signal_channels:  int = 9,
        seq_len:            int = 10,
        profile_dim:        int = 5,
        device:             str = "cpu",
    ):
        self.predictor         = predictor.to(device)
        self.predictor.eval()
        self.n_channels        = n_signal_channels
        self.seq_len           = seq_len
        self.profile_dim       = profile_dim
        self.device            = device
        self.feature_dim       = n_signal_channels * FEATURES_PER_CHANNEL  # C×9
        self.state_dim         = self.feature_dim * 2 + profile_dim        # curr + pred + prof

    # ------------------------------------------------------------------
    def _window_to_feature(self, window: np.ndarray) -> np.ndarray:
        """Extract feature vector from a single window (W, C)."""
        return extract_statistical_features(window)   # (feature_dim,)

    def _predict_next(self, seq_of_features: np.ndarray) -> np.ndarray:
        """
        Run LSTM on a sequence of feature vectors.

        Parameters
        ----------
        seq_of_features : (seq_len, feature_dim)

        Returns
        -------
        pred : (feature_dim,)
        """
        x = torch.from_numpy(seq_of_features[np.newaxis]).float().to(self.device)
        with torch.no_grad():
            feat_pred, _ = self.predictor(x)
        return feat_pred.squeeze(0).cpu().numpy()

    def build(
        self,
        window_sequence: np.ndarray,   # (seq_len, W, C)
        profile_meta:    Dict[str, Any],
    ) -> np.ndarray:
        """
        Build the personalised RL state vector.

        Parameters
        ----------
        window_sequence : (seq_len, window_size, n_channels)
        profile_meta    : dict with key 'profile' → sub-dict

        Returns
        -------
        state : (state_dim,) float32
        """
        # 1. Current features — from the LAST window in the sequence
        current_window   = window_sequence[-1]              # (W, C)
        current_features = self._window_to_feature(current_window)  # (F,)

        # 2. Predicted features — LSTM over the sequence of feature vectors
        seq_features = np.stack(
            [self._window_to_feature(window_sequence[i])
             for i in range(len(window_sequence))],
            axis=0,
        )  # (seq_len, F)
        predicted_features = self._predict_next(seq_features)  # (F,)

        # 3. Profile vector
        profile_vec = build_profile_vector(profile_meta)[:self.profile_dim]
        if len(profile_vec) < self.profile_dim:
            profile_vec = np.pad(profile_vec, (0, self.profile_dim - len(profile_vec)))

        # 4. Concatenate
        state = np.concatenate([current_features, predicted_features, profile_vec])
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        return state.astype(np.float32)

    @property
    def state_size(self) -> int:
        return self.state_dim


def load_state_builder(
    checkpoint_path: str | Path,
    cfg_model: Dict[str, Any],
    n_signal_channels: int = 9,
    device: str = "cpu",
) -> StateBuilder:
    """Load a trained TemporalPredictor and wrap in StateBuilder."""
    predictor = build_model(cfg_model)
    ckpt = torch.load(checkpoint_path, map_location=device)
    predictor.load_state_dict(ckpt["model_state"])
    logger.info(f"Loaded predictor from {checkpoint_path}")
    return StateBuilder(
        predictor=predictor,
        n_signal_channels=n_signal_channels,
        seq_len=cfg_model.get("seq_len", 10),
        profile_dim=cfg_model.get("state_builder", {}).get("profile_dim", 5),
        device=device,
    )
