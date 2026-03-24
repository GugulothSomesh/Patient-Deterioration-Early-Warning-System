# src/pipelines/train_end_to_end.py
"""
Phase 3 Pipeline: Train RL Agent End-to-End  (Optimised)
==========================================================
New features vs v1:
  --fast     : Fast mode (15 episodes, 2000 windows, ~5 min on CPU)
  --no-resume: Force restart even if checkpoints exist
  --eval-only: Skip training, just evaluate latest checkpoint

Run:
    python -m src.pipelines.train_end_to_end               # normal mode
    python -m src.pipelines.train_end_to_end --fast        # fast mode
    python -m src.pipelines.train_end_to_end --eval-only   # eval only
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.config import get_config
from src.utils.logger import logger, setup_logger
from src.utils.io import load_npz, load_pickle, save_json, load_json
from src.models.lstm_predictor import build_model
from src.models.state_builder import StateBuilder
from src.rl.train_rl import train_dqn, evaluate_dqn
from src.rl.dqn_agent import DQNAgent


def run(fast_mode: bool = False, resume: bool = True, eval_only: bool = False):
    cfg      = get_config()
    proc_dir = cfg.get_output_dir("processed_data")
    ckpt_dir = cfg.get_output_dir("checkpoints")
    met_dir  = cfg.get_output_dir("metrics")
    setup_logger(cfg.get_output_dir("base") / "train_rl.log")

    m_cfg  = dict(cfg.model["temporal_model"])
    rl_cfg = dict(cfg.rl)
    seed   = rl_cfg.get("dqn", {}).get("seed", 42)

    # ── Validate inputs ───────────────────────────────────────────────────
    required = [
        proc_dir / "windows_train.npz",
        proc_dir / "windows_test.npz",
        proc_dir / "data_summary.json",
        ckpt_dir / "temporal_model_best.pt",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        for m in missing:
            logger.error(f"Missing: {m}")
        logger.error("Run prepare_data.py and train_temporal.py first.")
        sys.exit(1)

    # ── Load windowed data ────────────────────────────────────────────────
    summary    = load_json(proc_dir / "data_summary.json")
    feat_dim   = summary["feature_dim"]
    n_channels = summary["n_channels"]
    logger.info(f"Data: feat_dim={feat_dim} n_channels={n_channels}")

    tr = load_npz(proc_dir / "windows_train.npz")
    te = load_npz(proc_dir / "windows_test.npz")

    X_tr, y_tr = tr["X"], tr["y"]
    X_te, y_te = te["X"], te["y"]
    m_tr = load_pickle(proc_dir / "meta_train.pkl")
    m_te = load_pickle(proc_dir / "meta_test.pkl")

    logger.info(f"Loaded train={len(X_tr):,}  test={len(X_te):,} windows")

    # ── Load LSTM predictor ───────────────────────────────────────────────
    ckpt  = torch.load(ckpt_dir / "temporal_model_best.pt", map_location="cpu")
    m_cfg["input_size"]  = feat_dim
    m_cfg["output_size"] = feat_dim
    predictor = build_model(m_cfg)
    predictor.load_state_dict(ckpt["model_state"])
    predictor.eval()
    logger.info("LSTM predictor loaded")

    profile_dim = cfg.model["state_builder"]["profile_dim"]
    seq_len     = m_cfg["seq_len"]
    device      = rl_cfg.get("dqn", {}).get("device", "cpu")

    state_builder = StateBuilder(
        predictor=predictor,
        n_signal_channels=n_channels,
        seq_len=seq_len,
        profile_dim=profile_dim,
        device=device,
    )
    logger.info(f"StateBuilder ready | state_dim={state_builder.state_size}")

    n_actions = rl_cfg.get("environment", {}).get("n_actions", 5)

    # ── Eval-only mode ────────────────────────────────────────────────────
    if eval_only:
        # Find best or final checkpoint
        for ckpt_name in ["dqn_best.pt", "dqn_final.pt"]:
            cpath = ckpt_dir / ckpt_name
            if cpath.exists():
                logger.info(f"Eval-only: loading {ckpt_name}")
                agent = DQNAgent(
                    state_dim=state_builder.state_size,
                    n_actions=n_actions,
                    cfg=rl_cfg,
                    device=device,
                )
                agent.load(str(cpath))
                test_metrics = evaluate_dqn(
                    agent=agent,
                    X_test=X_te, y_test=y_te, meta_test=m_te,
                    state_builder=state_builder,
                    cfg_rl=rl_cfg,
                )
                save_json(met_dir / "rl_test_metrics.json", test_metrics)
                logger.info(f"Eval metrics saved -> {met_dir}/rl_test_metrics.json")
                return {"test_metrics": test_metrics}
        logger.error("No DQN checkpoint found for eval-only mode.")
        sys.exit(1)

    # ── Train ─────────────────────────────────────────────────────────────
    mode_str = "FAST" if fast_mode else "NORMAL"
    logger.info(f"Starting RL training in {mode_str} mode")
    t_start = time.time()

    history = train_dqn(
        X_train=X_tr,
        y_train=y_tr,
        meta_train=m_tr,
        state_builder=state_builder,
        cfg_rl=rl_cfg,
        output_dir=ckpt_dir,
        seed=seed,
        fast_mode=fast_mode,
        resume=resume,
    )

    logger.info(f"Training wall-clock time: {(time.time()-t_start)/60:.1f} minutes")

    # ── Evaluate ──────────────────────────────────────────────────────────
    # Load best checkpoint for evaluation
    best_ckpt = ckpt_dir / "dqn_best.pt"
    final_ckpt = ckpt_dir / "dqn_final.pt"
    eval_ckpt = best_ckpt if best_ckpt.exists() else final_ckpt

    agent = DQNAgent(
        state_dim=state_builder.state_size,
        n_actions=n_actions,
        cfg=rl_cfg,
        device=device,
    )
    if eval_ckpt.exists():
        agent.load(str(eval_ckpt))
        logger.info(f"Evaluating using {eval_ckpt.name}")

    test_metrics = evaluate_dqn(
        agent=agent,
        X_test=X_te,
        y_test=y_te,
        meta_test=m_te,
        state_builder=state_builder,
        cfg_rl=rl_cfg,
    )

    save_json(met_dir / "rl_test_metrics.json", test_metrics)
    logger.info(f"RL test metrics -> {met_dir}/rl_test_metrics.json")
    logger.info(f"Final: {test_metrics}")

    return {"history": history, "test_metrics": test_metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for patient deterioration")
    parser.add_argument(
        "--fast", action="store_true",
        help="Fast mode: fewer episodes, smaller data subset (~5 min on CPU)"
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Force restart training even if checkpoints exist"
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; evaluate latest checkpoint on test set"
    )
    args = parser.parse_args()
    run(
        fast_mode=args.fast,
        resume=not args.no_resume,
        eval_only=args.eval_only,
    )
