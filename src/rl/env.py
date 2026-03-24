# src/rl/env.py
"""
Patient Deterioration RL Environment
======================================
A Gymnasium-compatible custom environment where:
  - State  : personalised physiological feature vector
  - Actions: 0=no_alert 1=low 2=medium 3=high 4=critical
  - Episode: one patient session (sequence of windows)
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.rl.rewards import RewardCalculator
from src.models.state_builder import StateBuilder
from src.utils.logger import logger


class PatientEnv(gym.Env):
    """
    Custom RL environment for patient deterioration alerting.

    Parameters
    ----------
    window_sequences : list of (seq_len, W, C) arrays — one per episode
    labels           : list of int label arrays (one per episode, length ~ n_windows)
    state_builder    : StateBuilder instance
    reward_cfg       : dict matching configs/rl.yaml reward section
    metadata         : list of meta dicts (one per episode)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        window_sequences: List[np.ndarray],
        labels:           List[np.ndarray],
        state_builder:    StateBuilder,
        reward_cfg:       Dict[str, Any],
        metadata_list:    Optional[List[Dict[str, Any]]] = None,
        max_steps:        int = 200,
    ):
        super().__init__()
        self.window_sequences = window_sequences
        self.labels           = labels
        self.state_builder    = state_builder
        self.reward_calc      = RewardCalculator(reward_cfg)
        self.metadata_list    = metadata_list or [{} for _ in window_sequences]
        self.max_steps        = max_steps

        n_actions  = reward_cfg.get("environment", {}).get("n_actions", 5)
        state_dim  = state_builder.state_size

        self.action_space      = spaces.Discrete(n_actions)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )

        # Episode state
        self._ep_idx:         int = 0
        self._step_idx:       int = 0
        self._det_onset_step: int = -1
        self._current_labels: np.ndarray | None = None
        self._current_windows: np.ndarray | None = None
        self._current_meta:   Dict[str, Any] = {}

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        # Pick a random episode
        self._ep_idx = self.np_random.integers(0, len(self.window_sequences))
        self._current_windows = self.window_sequences[self._ep_idx]   # (T, W, C)
        self._current_labels  = self.labels[self._ep_idx]             # (T,)
        self._current_meta    = self.metadata_list[self._ep_idx]
        self._step_idx        = 0
        self._det_onset_step  = -1

        obs = self._get_obs()
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        label    = int(self._current_labels[self._step_idx])
        det_prob = self._get_det_prob()

        # Track deterioration onset
        if label == 1 and self._det_onset_step < 0:
            self._det_onset_step = self._step_idx
        elif label == 0:
            self._det_onset_step = -1

        steps_since = (self._step_idx - self._det_onset_step
                       if self._det_onset_step >= 0 else 0)

        reward = self.reward_calc.compute(
            action=action,
            label=label,
            det_prob=det_prob,
            steps_since_onset=steps_since,
        )

        self._step_idx += 1
        terminated = self._step_idx >= min(len(self._current_labels),
                                           len(self._current_windows),
                                           self.max_steps)
        truncated = False
        obs = self._get_obs() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32)

        info = {
            "label":    label,
            "det_prob": det_prob,
            "action":   action,
            "step":     self._step_idx,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        pass   # terminal rendering not used; dashboard handles visualisation

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """Build state vector for current step."""
        # Sequence of windows ending at current step
        seq_len = self.state_builder.seq_len
        start   = max(0, self._step_idx - seq_len)
        window_seq = self._current_windows[start:self._step_idx + 1]

        # Pad with zeros if not enough history yet
        if len(window_seq) < seq_len:
            pad = np.zeros(
                (seq_len - len(window_seq),
                 *self._current_windows.shape[1:]),
                dtype=np.float32,
            )
            window_seq = np.concatenate([pad, window_seq], axis=0)

        try:
            state = self.state_builder.build(window_seq, self._current_meta)
        except Exception as exc:
            logger.warning(f"StateBuilder error at step {self._step_idx}: {exc}")
            state = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        return state

    def _get_det_prob(self) -> float:
        """Get the LSTM-predicted deterioration probability at current step."""
        seq_len = self.state_builder.seq_len
        start   = max(0, self._step_idx - seq_len)
        window_seq = self._current_windows[start:self._step_idx + 1]
        if len(window_seq) < seq_len:
            return 0.0
        try:
            from src.features.feature_engineering import extract_statistical_features
            seq_feats = np.stack(
                [extract_statistical_features(window_seq[i])
                 for i in range(len(window_seq))], axis=0
            )[np.newaxis]   # (1, seq_len, F)
            import torch
            x = torch.from_numpy(seq_feats).float()
            with torch.no_grad():
                _, det_prob = self.state_builder.predictor(x)
            return float(det_prob.squeeze().item())
        except Exception:
            return 0.0


# ── Dataset → episode builder ─────────────────────────────────────────────────

def build_episodes(
    X:        np.ndarray,          # (N_windows, W, C)
    y:        np.ndarray,          # (N_windows,)
    meta:     List[Dict[str, Any]],
    seq_len:  int = 10,
    min_ep_len: int = 20,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
    """
    Group windows by session into per-episode arrays.

    Returns
    -------
    episode_windows : list of (T, W, C) arrays
    episode_labels  : list of (T,)  arrays
    episode_meta    : list of dicts
    """
    from collections import defaultdict
    sess_idx: Dict[str, List[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        sess_idx[m["session_id"]].append(i)

    ep_windows, ep_labels, ep_meta = [], [], []
    for sess, idxs in sess_idx.items():
        idxs = sorted(idxs)
        if len(idxs) < min_ep_len:
            continue
        ep_windows.append(X[idxs])
        ep_labels.append(y[idxs])
        ep_meta.append(meta[idxs[0]])

    logger.info(f"Built {len(ep_windows)} episodes (sessions) for RL")
    return ep_windows, ep_labels, ep_meta
