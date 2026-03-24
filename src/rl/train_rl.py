# src/rl/train_rl.py
"""
Optimised RL Training Loop
===========================
Changes vs v1:
  - Dataset subsampling  (max_train_windows cap)
  - Reward-based early stopping
  - Best-model tracking  (saves dqn_best.pt separately)
  - Per-episode timing with ETA
  - Fast-mode config overrides
  - Checkpoint resume support
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from src.rl.env import PatientEnv, build_episodes
from src.rl.dqn_agent import DQNAgent
from src.models.state_builder import StateBuilder
from src.utils.logger import logger
from src.utils.io import save_json


# ── Fast-mode config merger ───────────────────────────────────────────────────

def _apply_fast_mode(cfg_rl: Dict[str, Any]) -> Dict[str, Any]:
    """Merge fast_mode_overrides into dqn section."""
    cfg = {k: v for k, v in cfg_rl.items()}
    overrides = cfg.get("fast_mode_overrides", {})
    if overrides:
        dqn = dict(cfg.get("dqn", {}))
        for k, v in overrides.items():
            if k != "max_train_windows":
                dqn[k] = v
        cfg["dqn"] = dqn
        cfg["max_train_windows"] = overrides.get(
            "max_train_windows", cfg.get("max_train_windows", 5000)
        )
        logger.info("FAST MODE active — using reduced config")
    return cfg


# ── Reward-plateau early stopping ─────────────────────────────────────────────

class RLEarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 0.01):
        self.patience  = patience
        self.min_delta = min_delta
        self._best     = -float("inf")
        self._counter  = 0

    def step(self, mean_reward: float) -> bool:
        if mean_reward > self._best + self.min_delta:
            self._best    = mean_reward
            self._counter = 0
        else:
            self._counter += 1
        return self._counter >= self.patience


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _find_latest_checkpoint(output_dir: Path):
    ckpts = sorted(output_dir.glob("dqn_ep*.pt"))
    return ckpts[-1] if ckpts else None


def _format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"


# ── Main training function ────────────────────────────────────────────────────

def train_dqn(
    X_train:       np.ndarray,
    y_train:       np.ndarray,
    meta_train:    List[Dict[str, Any]],
    state_builder: StateBuilder,
    cfg_rl:        Dict[str, Any],
    output_dir:    Path,
    seed:          int = 42,
    fast_mode:     bool = False,
    resume:        bool = True,
) -> Dict[str, List]:
    """
    Optimised DQN training loop.

    Parameters
    ----------
    fast_mode : apply fast_mode_overrides from config
    resume    : if a checkpoint exists, resume from it
    """
    np.random.seed(seed)

    if fast_mode:
        cfg_rl = _apply_fast_mode(cfg_rl)

    dqn_cfg = cfg_rl.get("dqn", {})
    env_cfg = cfg_rl.get("environment", {})

    max_episodes = dqn_cfg.get("max_episodes",          40)
    max_steps    = dqn_cfg.get("max_steps_per_episode", 100)
    eval_every   = dqn_cfg.get("eval_every",            10)
    save_every   = dqn_cfg.get("save_every",            10)
    device       = dqn_cfg.get("device",                "cpu")
    es_patience  = dqn_cfg.get("early_stopping_patience", 8)
    es_delta     = dqn_cfg.get("early_stopping_min_delta", 0.01)

    # ── Subsample training data ───────────────────────────────────────────
    max_windows = int(cfg_rl.get("max_train_windows", 5000))
    if len(X_train) > max_windows:
        logger.info(f"Subsampling training data: {len(X_train):,} -> {max_windows:,} windows")
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X_train), size=max_windows, replace=False))
        X_train    = X_train[idx]
        y_train    = y_train[idx]
        meta_train = [meta_train[i] for i in idx]

    # ── Build episodes ────────────────────────────────────────────────────
    ep_win, ep_lbl, ep_meta = build_episodes(
        X_train, y_train, meta_train,
        seq_len=state_builder.seq_len,
    )
    if not ep_win:
        logger.error("No training episodes built — check data and windowing config")
        return {}

    env = PatientEnv(
        window_sequences=ep_win,
        labels=ep_lbl,
        state_builder=state_builder,
        reward_cfg=cfg_rl,
        metadata_list=ep_meta,
        max_steps=max_steps,
    )

    state_dim = state_builder.state_size
    n_actions = env_cfg.get("n_actions", 5)

    agent = DQNAgent(state_dim=state_dim, n_actions=n_actions, cfg=cfg_rl, device=device)

    # ── Resume from checkpoint ────────────────────────────────────────────
    start_ep = 1
    if resume:
        latest = _find_latest_checkpoint(output_dir)
        if latest:
            try:
                agent.load(str(latest))
                start_ep = int(latest.stem.replace("dqn_ep", "")) + 1
                logger.info(f"Resumed from {latest.name} -> starting episode {start_ep}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint {latest}: {e} — starting fresh")
        else:
            logger.info("No checkpoint found — starting fresh")

    history: Dict[str, List] = {
        "episode_rewards": [],
        "episode_lengths": [],
        "losses":          [],
        "epsilon_trace":   [],
        "alert_counts":    [],
    }

    early_stop  = RLEarlyStopping(patience=es_patience, min_delta=es_delta)
    best_reward = -float("inf")
    ep_times:   List[float] = []

    logger.info(
        f"DQN training | episodes={max_episodes} start={start_ep} | "
        f"state_dim={state_dim} | episodes={len(ep_win)} sessions | "
        f"buffer={dqn_cfg.get('buffer_size',3000)} batch={dqn_cfg.get('batch_size',32)}"
    )

    for ep in range(start_ep, max_episodes + 1):
        t0 = time.time()
        obs, _ = env.reset()
        ep_reward    = 0.0
        ep_losses    = []
        alert_counts = [0] * n_actions

        for _ in range(max_steps):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(obs, action, reward, next_obs, done)
            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)

            alert_counts[action] += 1
            ep_reward += reward
            obs = next_obs
            if done:
                break

        ep_time = time.time() - t0
        ep_times.append(ep_time)

        history["episode_rewards"].append(round(ep_reward, 4))
        history["episode_lengths"].append(env._step_idx)
        history["losses"].append(round(float(np.mean(ep_losses)), 6) if ep_losses else 0.0)
        history["epsilon_trace"].append(round(agent.epsilon, 4))
        history["alert_counts"].append(alert_counts)

        # ── Progress log with ETA ─────────────────────────────────────────
        if ep % eval_every == 0 or ep == start_ep:
            window  = history["episode_rewards"][-eval_every:]
            avg_r   = float(np.mean(window))
            avg_t   = float(np.mean(ep_times[-eval_every:]))
            eta     = _format_eta((max_episodes - ep) * avg_t)
            n_ep_done = ep - start_ep + 1

            logger.info(
                f"[{ep:3d}/{max_episodes}] "
                f"avg_reward={avg_r:+.3f} | "
                f"epsilon={agent.epsilon:.3f} | "
                f"loss={history['losses'][-1]:.5f} | "
                f"buf={len(agent.buffer):,} | "
                f"{avg_t:.1f}s/ep | ETA {eta}"
            )

            # Save best model whenever reward improves
            if avg_r > best_reward:
                best_reward = avg_r
                agent.save(str(output_dir / "dqn_best.pt"))
                logger.info(f"  * Best reward updated: {best_reward:+.3f} -> dqn_best.pt")

            # RL early stopping check
            if n_ep_done >= eval_every and early_stop.step(avg_r):
                logger.info(
                    f"RL early stopping triggered at episode {ep} "
                    f"(no improvement for {es_patience} eval windows)"
                )
                break

        # Periodic checkpoint
        if ep % save_every == 0:
            agent.save(str(output_dir / f"dqn_ep{ep:04d}.pt"))

    # Always save final state
    agent.save(str(output_dir / "dqn_final.pt"))
    save_json(output_dir / "rl_history.json", history)
    total_time = sum(ep_times)
    logger.info(
        f"RL training done | {len(history['episode_rewards'])} episodes | "
        f"best_reward={best_reward:+.3f} | total_time={_format_eta(total_time)}"
    )
    return history


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_dqn(
    agent:         DQNAgent,
    X_test:        np.ndarray,
    y_test:        np.ndarray,
    meta_test:     List[Dict[str, Any]],
    state_builder: StateBuilder,
    cfg_rl:        Dict[str, Any],
) -> Dict[str, Any]:
    """Greedy rollout on test set. Returns evaluation metrics dict."""
    ep_win, ep_lbl, ep_meta = build_episodes(
        X_test, y_test, meta_test, seq_len=state_builder.seq_len
    )
    if not ep_win:
        return {}

    max_steps = cfg_rl.get("dqn", {}).get("max_steps_per_episode", 100)
    env = PatientEnv(
        window_sequences=ep_win,
        labels=ep_lbl,
        state_builder=state_builder,
        reward_cfg=cfg_rl,
        metadata_list=ep_meta,
        max_steps=max_steps,
    )

    all_actions, all_labels = [], []
    total_reward = 0.0

    for _ in range(len(ep_win)):
        obs, _ = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            all_actions.append(action)
            all_labels.append(info["label"])
            total_reward += reward

    all_actions = np.array(all_actions)
    all_labels  = np.array(all_labels)
    pred_bin    = (all_actions > 0).astype(int)
    true_bin    = all_labels

    from sklearn.metrics import (
        precision_score, recall_score, f1_score, confusion_matrix
    )
    precision        = float(precision_score(true_bin, pred_bin, zero_division=0))
    recall           = float(recall_score(true_bin,    pred_bin, zero_division=0))
    f1               = float(f1_score(true_bin,        pred_bin, zero_division=0))
    cm               = confusion_matrix(true_bin, pred_bin).tolist()
    false_alarm_rate = float(
        np.sum((pred_bin == 1) & (true_bin == 0)) /
        max(np.sum(true_bin == 0), 1)
    )

    # Early detection rate (within 5 steps of onset)
    onsets    = np.where(np.diff(true_bin, prepend=0) == 1)[0]
    early_det = sum(
        1 for o in onsets
        if any(all_actions[o:min(o + 5, len(all_actions))] > 0)
    )
    early_det_rate = early_det / max(len(onsets), 1)

    action_dist = {
        f"action_{i}": int(np.sum(all_actions == i))
        for i in range(env.action_space.n)
    }

    metrics = {
        "precision":            round(precision,        4),
        "recall":               round(recall,           4),
        "f1_score":             round(f1,               4),
        "false_alarm_rate":     round(false_alarm_rate, 4),
        "early_detection_rate": round(early_det_rate,   4),
        "avg_detection_delay":  0.0,
        "total_reward":         round(total_reward,     2),
        "n_steps":              int(len(all_actions)),
        "confusion_matrix":     cm,
        "action_distribution":  action_dist,
    }
    logger.info(f"DQN Eval: {metrics}")
    return metrics
