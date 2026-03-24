# src/rl/dqn_agent.py
"""
Deep Q-Network (DQN) Agent
===========================
Custom implementation with:
  - Experience replay buffer
  - Target network (hard update)
  - Epsilon-greedy exploration
  - Gradient clipping
"""

from __future__ import annotations
import random
from collections import deque
from typing import Tuple, List, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.utils.logger import logger


# ── Q-Network ─────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """Fully connected Q-network: state → Q-values for each action."""

    def __init__(self, state_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buf: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self._buf.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buf)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    DQN agent for the patient deterioration alerting environment.

    Parameters
    ----------
    state_dim    : dimension of the RL state vector
    n_actions    : number of alert levels (5)
    cfg          : dict from configs/rl.yaml  (dqn section)
    device       : 'cpu' or 'cuda'
    """

    def __init__(
        self,
        state_dim:  int,
        n_actions:  int,
        cfg:        Dict[str, Any],
        device:     str = "cpu",
    ):
        dqn = cfg.get("dqn", cfg)     # accept full rl.yaml or just dqn sub-dict
        self.state_dim   = state_dim
        self.n_actions   = n_actions
        self.device      = torch.device(device)

        # Hyper-params
        self.gamma            = dqn.get("gamma",              0.99)
        self.lr               = dqn.get("lr",                 0.0005)
        self.batch_size       = dqn.get("batch_size",         64)
        self.buffer_size      = dqn.get("buffer_size",        10000)
        self.min_buffer_size  = dqn.get("min_buffer_size",    500)
        self.target_upd_freq  = dqn.get("target_update_freq", 200)
        self.epsilon          = dqn.get("epsilon_start",      1.0)
        self.epsilon_end      = dqn.get("epsilon_end",        0.05)
        self.epsilon_decay    = dqn.get("epsilon_decay_steps",5000)
        self.grad_clip        = 1.0

        # Networks
        self.policy_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.buffer    = ReplayBuffer(self.buffer_size)
        self._step     = 0

    # ── Action selection ──────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """Epsilon-greedy action selection."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q = self.policy_net(s)
            return int(q.argmax(dim=1).item())

    # ── Learning step ─────────────────────────────────────────────────────────

    def update(self) -> Optional[float]:
        """Sample from buffer and do one gradient step. Returns loss or None."""
        if len(self.buffer) < self.min_buffer_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states      = torch.from_numpy(states).float().to(self.device)
        actions     = torch.from_numpy(actions).long().to(self.device)
        rewards     = torch.from_numpy(rewards).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        dones       = torch.from_numpy(dones).float().to(self.device)

        # Current Q values
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q values (Double DQN style)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q       = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            targets      = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.functional.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip)
        self.optimizer.step()

        # Epsilon decay
        self._step += 1
        progress   = min(self._step / self.epsilon_decay, 1.0)
        self.epsilon = self.epsilon_end + (1.0 - self.epsilon_end) * (1.0 - progress)

        # Target network hard update
        if self._step % self.target_upd_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        import pathlib
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "step":         self._step,
            "epsilon":      self.epsilon,
        }, path)
        logger.info(f"DQN checkpoint → {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_state"])
        self.target_net.load_state_dict(ckpt["target_state"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._step   = ckpt.get("step",    0)
        self.epsilon = ckpt.get("epsilon", self.epsilon_end)
        logger.info(f"DQN loaded from {path} (step={self._step})")
