# tests/test_pipeline.py
"""
Unit tests for core pipeline components.
Run:  python -m pytest tests/ -v
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ── Feature engineering ───────────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_statistical_features_shape(self):
        from src.features.feature_engineering import (
            extract_statistical_features, FEATURES_PER_CHANNEL,
        )
        W, C = 256, 9
        window = np.random.randn(W, C).astype(np.float32)
        feat   = extract_statistical_features(window)
        assert feat.shape == (C * FEATURES_PER_CHANNEL,)

    def test_statistical_features_with_nans(self):
        from src.features.feature_engineering import extract_statistical_features
        window = np.random.randn(256, 5).astype(np.float32)
        window[10:50, 2] = np.nan
        feat = extract_statistical_features(window)
        assert np.all(np.isfinite(feat))

    def test_batch_features_shape(self):
        from src.features.feature_engineering import (
            extract_batch_features, FEATURES_PER_CHANNEL,
        )
        N, W, C = 32, 128, 6
        X = np.random.randn(N, W, C).astype(np.float32)
        F = extract_batch_features(X)
        assert F.shape == (N, C * FEATURES_PER_CHANNEL)

    def test_build_sequences(self):
        from src.features.feature_engineering import build_sequences
        N, D, seq_len = 50, 27, 10
        F = np.random.randn(N, D).astype(np.float32)
        y = np.random.randint(0, 2, size=N).astype(np.int32)
        Xs, ys = build_sequences(F, y, seq_len=seq_len)
        assert Xs.shape == (N - seq_len, seq_len, D)
        assert ys.shape == (N - seq_len,)


# ── Preprocessing ─────────────────────────────────────────────────────────────

class TestPreprocessing:
    def _make_records(self, n: int = 500):
        """Generate minimal valid unified-schema records."""
        recs = []
        for i in range(n):
            recs.append({
                "dataset_name": "test",
                "patient_id":   "P1",
                "session_id":   "S1",
                "timestamp":    float(i) / 32,
                "signals": {
                    "ecg":         float(np.random.randn()),
                    "ppg":         float(np.random.randn()),
                    "respiration": float(np.random.uniform(8, 25)),
                    "temperature": float(np.random.uniform(36, 38)),
                    "heart_rate":  float(np.random.uniform(60, 100)),
                    "spo2":        float(np.random.uniform(95, 100)),
                    "acc_x": 0.0, "acc_y": 0.0, "acc_z": 9.8,
                },
                "profile": {"age": 45, "sex": 1, "baseline_hr": 72,
                            "risk_score": 0.0, "dataset_id": 99},
                "label":         0,
                "deterioration": 0,
            })
        return recs

    def test_records_to_dataframe(self):
        from src.preprocessing.clean_signals import records_to_dataframe
        recs = self._make_records(100)
        df   = records_to_dataframe(recs)
        assert len(df) == 100
        assert "ecg" in df.columns
        assert "patient_id" in df.columns

    def test_clean_dataframe(self):
        from src.preprocessing.clean_signals import records_to_dataframe, clean_dataframe
        recs = self._make_records(200)
        df   = records_to_dataframe(recs)
        cleaned = clean_dataframe(df)
        assert len(cleaned) > 0

    def test_windowing(self):
        from src.preprocessing.clean_signals import records_to_dataframe
        from src.preprocessing.windowing import create_windows
        recs = self._make_records(1000)
        df   = records_to_dataframe(recs)
        X, y, meta = create_windows(df, signal_cols=["ecg","ppg","heart_rate"],
                                    window_size=64, stride=32)
        assert X.ndim == 3
        assert X.shape[1] == 64
        assert X.shape[2] == 3
        assert len(y) == len(X) == len(meta)

    def test_subject_split_no_leakage(self):
        from src.preprocessing.clean_signals import records_to_dataframe
        from src.preprocessing.windowing import create_windows, subject_split

        # Multiple subjects
        recs = []
        for pid in ["P1","P2","P3","P4","P5"]:
            for i in range(200):
                recs.append({
                    "dataset_name": "test", "patient_id": pid,
                    "session_id": f"{pid}_0", "timestamp": float(i),
                    "signals": {"ecg": float(np.random.randn()),
                                "ppg": float(np.random.randn()),
                                "heart_rate": 75.0},
                    "profile": {"age":None,"sex":None,"baseline_hr":None,
                                "risk_score":0.0,"dataset_id":0},
                    "label": 0, "deterioration": 0,
                })
        df = records_to_dataframe(recs)
        X, y, meta = create_windows(df, signal_cols=["ecg","ppg","heart_rate"],
                                    window_size=32, stride=16)
        (_, _, m_tr), (_, _, m_va), (_, _, m_te) = subject_split(
            X, y, meta, seed=42
        )
        tr_subjs = {m["patient_id"] for m in m_tr}
        va_subjs = {m["patient_id"] for m in m_va}
        te_subjs = {m["patient_id"] for m in m_te}
        # No overlap between splits
        assert not (tr_subjs & va_subjs)
        assert not (tr_subjs & te_subjs)
        assert not (va_subjs & te_subjs)


# ── LSTM Model ────────────────────────────────────────────────────────────────

class TestTemporalModel:
    def test_forward_lstm(self):
        from src.models.lstm_predictor import TemporalPredictor
        model = TemporalPredictor(input_size=27, hidden_size=64,
                                  num_layers=2, model_type="LSTM", output_size=27)
        x = torch.randn(8, 10, 27)
        feat, det = model(x)
        assert feat.shape == (8, 27)
        assert det.shape  == (8, 1)
        assert (det >= 0).all() and (det <= 1).all()

    def test_forward_gru(self):
        from src.models.lstm_predictor import TemporalPredictor
        model = TemporalPredictor(input_size=18, hidden_size=32,
                                  num_layers=1, model_type="GRU", output_size=18)
        x = torch.randn(4, 5, 18)
        feat, det = model(x)
        assert feat.shape == (4, 18)

    def test_build_model(self):
        from src.models.lstm_predictor import build_model
        cfg = {"type":"LSTM","input_size":27,"hidden_size":64,
               "num_layers":2,"dropout":0.3,"output_size":27}
        model = build_model(cfg)
        assert isinstance(model, torch.nn.Module)

    def test_early_stopping(self):
        from src.models.lstm_predictor import build_model, EarlyStopping
        cfg   = {"type":"GRU","input_size":9,"hidden_size":16,
                 "num_layers":1,"dropout":0.0,"output_size":9}
        model = build_model(cfg)
        es    = EarlyStopping(patience=3)
        for _ in range(3):
            es.step(1.0, model)
        assert es.step(1.0, model)   # 4th non-improvement → stop


# ── RL Environment ────────────────────────────────────────────────────────────

class TestRLEnvironment:
    def _make_dummy_state_builder(self, state_dim: int = 59):
        """A minimal stub for StateBuilder."""
        class _StubBuilder:
            state_size = state_dim
            seq_len    = 10
            predictor  = None

            def build(self, window_seq, meta):
                return np.random.randn(state_dim).astype(np.float32)

        return _StubBuilder()

    def test_env_reset_step(self):
        from src.rl.env import PatientEnv
        W, C = 32, 3
        n_episodes = 3
        ep_len     = 50
        windows = [np.random.randn(ep_len, W, C).astype(np.float32)
                   for _ in range(n_episodes)]
        labels  = [np.random.randint(0, 2, size=ep_len) for _ in range(n_episodes)]
        builder = self._make_dummy_state_builder(59)
        cfg_rl  = {"environment":{"n_actions":5},"rewards":{}}
        env = PatientEnv(windows, labels, builder, cfg_rl, max_steps=20)
        obs, _ = env.reset()
        assert obs.shape == (59,)
        obs2, rew, term, trunc, info = env.step(0)
        assert isinstance(rew, float)
        assert "label" in info

    def test_dqn_agent_select_and_update(self):
        from src.rl.dqn_agent import DQNAgent
        cfg = {"dqn": {"gamma":0.99,"lr":0.001,"batch_size":8,
                       "buffer_size":100,"min_buffer_size":16,
                       "target_update_freq":50,"epsilon_start":1.0,
                       "epsilon_end":0.05,"epsilon_decay_steps":100,
                       "device":"cpu"}}
        agent = DQNAgent(state_dim=20, n_actions=5, cfg=cfg)
        state = np.random.randn(20).astype(np.float32)
        for _ in range(20):
            a  = agent.select_action(state)
            ns = np.random.randn(20).astype(np.float32)
            agent.store(state, a, 1.0, ns, False)
            state = ns
        loss = agent.update()
        assert loss is not None


# ── Reward calculator ─────────────────────────────────────────────────────────

class TestRewards:
    def test_false_alarm_is_negative(self):
        from src.rl.rewards import RewardCalculator
        rc = RewardCalculator({})
        r = rc.compute(action=3, label=0)   # high alert during normal
        assert r < 0

    def test_missed_deterioration_is_very_negative(self):
        from src.rl.rewards import RewardCalculator
        rc = RewardCalculator({})
        r = rc.compute(action=0, label=1)   # no alert during deterioration
        assert r < -1.0

    def test_correct_critical_is_high_positive(self):
        from src.rl.rewards import RewardCalculator
        rc = RewardCalculator({})
        r = rc.compute(action=4, label=1, det_prob=0.9)
        assert r > 1.0


# ── Evaluation metrics ────────────────────────────────────────────────────────

class TestMetrics:
    def test_rl_alert_metrics_keys(self):
        from src.evaluation.metrics import rl_alert_metrics
        actions = np.array([0,1,2,3,4,0,1,0,2,3])
        labels  = np.array([0,0,1,1,1,0,1,0,1,1])
        m = rl_alert_metrics(actions, labels)
        for key in ["precision","recall","f1_score","false_alarm_rate",
                    "confusion_matrix","action_distribution"]:
            assert key in m

    def test_regression_metrics(self):
        from src.evaluation.metrics import regression_metrics
        y_true = np.random.randn(100).astype(np.float32)
        y_pred = y_true + 0.1 * np.random.randn(100).astype(np.float32)
        m = regression_metrics(y_true, y_pred)
        assert m["mae"] > 0
        assert m["rmse"] >= m["mae"]
