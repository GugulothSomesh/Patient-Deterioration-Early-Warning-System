# src/models/lstm_predictor.py
"""
Temporal Prediction Model (LSTM / GRU)
=======================================
Input : sequence of feature vectors  (batch, seq_len, feature_dim)
Output: predicted feature vector 1 step ahead  (batch, feature_dim)
        AND a deterioration probability scalar  (batch, 1)
"""

from __future__ import annotations
from typing import Tuple, Dict, Any

import torch
import torch.nn as nn
import numpy as np

from src.utils.logger import logger


class TemporalPredictor(nn.Module):
    """
    Unified LSTM / GRU model for physiological feature prediction.

    Parameters
    ----------
    input_size   : feature vector dimension per timestep
    hidden_size  : RNN hidden units
    num_layers   : number of stacked RNN layers
    dropout      : dropout between RNN layers
    model_type   : 'LSTM' or 'GRU'
    output_size  : feature vector to predict (usually == input_size)
    """

    def __init__(
        self,
        input_size:  int = 27,
        hidden_size: int = 128,
        num_layers:  int = 2,
        dropout:     float = 0.3,
        model_type:  str = "LSTM",
        output_size: int = 27,
    ):
        super().__init__()
        self.model_type  = model_type.upper()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        rnn_cls = nn.LSTM if self.model_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

        # Feature regression head (predict next feature vector)
        self.feature_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size),
        )

        # Deterioration classification head
        self.det_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        feat_pred : (batch, output_size)  — predicted feature vector
        det_prob  : (batch, 1)            — deterioration probability
        """
        out, _ = self.rnn(x)                  # (batch, seq, hidden)
        last    = self.dropout(out[:, -1, :]) # take last timestep
        feat_pred = self.feature_head(last)
        det_prob  = self.det_head(last)
        return feat_pred, det_prob

    def predict_numpy(
        self,
        x: np.ndarray,
        device: str = "cpu",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper for inference from numpy input."""
        self.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x).float().to(device)
            feat, det = self(xt)
        return feat.cpu().numpy(), det.cpu().numpy()


# ── Training utilities ────────────────────────────────────────────────────────

def build_model(cfg_model: Dict[str, Any]) -> TemporalPredictor:
    """Instantiate model from config dict."""
    return TemporalPredictor(
        input_size=cfg_model.get("input_size", 27),
        hidden_size=cfg_model.get("hidden_size", 128),
        num_layers=cfg_model.get("num_layers", 2),
        dropout=cfg_model.get("dropout", 0.3),
        model_type=cfg_model.get("type", "LSTM"),
        output_size=cfg_model.get("output_size", 27),
    )


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_state: Dict | None = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        """Returns True when training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            logger.info(f"Restored best model (val_loss={self.best_loss:.5f})")
