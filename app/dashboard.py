# app/dashboard.py
"""
Patient Deterioration Monitoring Dashboard  v2
================================================
Improvements vs v1:
  - RL status: detects any dqn_*.pt checkpoint (not just dqn_final.pt)
  - New page: Patient Risk Score Trend (alert progression + risk over time)
  - RL Training page: shows partial history even if training incomplete
  - Alert Decisions: works with partial / best checkpoint metrics
Launch:
    streamlit run app/dashboard.py
"""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Patient Deterioration Monitor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 1px solid #2d3446;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
        margin: 4px 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00b4d8; }
    .metric-label { font-size: 0.85rem; color: #8b9ab5; margin-top: 4px; }
    .alert-critical { color: #dc3545; font-weight: bold; font-size: 1.2rem; }
    .alert-high     { color: #fd7e14; font-weight: bold; font-size: 1.2rem; }
    .alert-medium   { color: #ffc107; font-weight: bold; font-size: 1.1rem; }
    .alert-low      { color: #0dcaf0; font-size: 1.1rem; }
    .alert-none     { color: #6c757d; font-size: 1.1rem; }
    div[data-testid="metric-container"] {
        background: #1a1f2e;
        border: 1px solid #2d3446;
        border-radius: 10px;
        padding: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #1a1f2e; border-radius: 8px 8px 0 0;
        padding: 8px 20px; color: #8b9ab5;
    }
    .stTabs [aria-selected="true"] { background: #252b3b; color: #00b4d8; }
</style>
""", unsafe_allow_html=True)

# ── Safe imports ──────────────────────────────────────────────────────────────
try:
    from src.utils.config import get_config
    from src.utils.io import load_npz, load_pickle, load_json
    from src.evaluation.plots import (
        plot_signals, plot_alert_timeline, plot_training_curves,
        plot_confusion_matrix, plot_action_distribution,
    )
    IMPORTS_OK = True
except Exception as e:
    IMPORTS_OK = False
    IMPORT_ERROR = str(e)


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _get_config():
    return get_config()


@st.cache_data(show_spinner=False)
def _load_json_safe(path: str):
    p = Path(path)
    return load_json(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_windows(proc_dir: str, split: str):
    p = Path(proc_dir) / f"windows_{split}.npz"
    return load_npz(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_meta(proc_dir: str, split: str):
    p = Path(proc_dir) / f"meta_{split}.pkl"
    return load_pickle(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_cleaned_df(proc_dir: str):
    import pandas as pd
    p = Path(proc_dir) / "cleaned_data.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_resource(show_spinner=False)
def _load_inference_components():
    from src.pipelines.inference import load_components
    try:
        return load_components(), None
    except Exception as e:
        return None, str(e)


# ── RL checkpoint detection (FIX: detect any checkpoint, not just final) ──────

def _detect_rl_checkpoint(ckpt_dir: str) -> tuple[bool, str]:
    """
    Returns (found: bool, description: str).
    Checks in priority: dqn_best.pt → dqn_final.pt → dqn_ep*.pt
    """
    base = Path(ckpt_dir)
    for name in ["dqn_best.pt", "dqn_final.pt"]:
        if (base / name).exists():
            return True, name
    eps = sorted(base.glob("dqn_ep*.pt"))
    if eps:
        return True, eps[-1].name
    return False, ""


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown("## 🏥 Patient Monitor")
        st.markdown("---")
        page = st.radio(
            "Navigate",
            [
                "🏠 Overview",
                "📊 Data Explorer",
                "🔍 Signal Viewer",
                "🧠 Model Predictions",
                "🚨 Alert Decisions",
                "📈 RL Training",
                "📉 Risk Score Trend",
                "🧪 Live Inference",
                "⚙️ Configuration",
                "📖 Project Explanation",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            "<small style='color:#8b9ab5'>Predictive RL Framework<br>"
            "for Early Warning of<br>Patient Deterioration</small>",
            unsafe_allow_html=True,
        )
    return page


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_overview():
    st.markdown("# 🏥 Patient Deterioration Early Warning System")
    st.markdown(
        "Predictive RL Framework combining wearable + clinical sensor data "
        "to detect and alert on patient deterioration **before it becomes critical**."
    )
    if not IMPORTS_OK:
        st.error(f"Import error: {IMPORT_ERROR}"); return

    cfg      = _get_config()
    proc_dir = str(cfg.get_output_dir("processed_data"))
    met_dir  = str(cfg.get_output_dir("metrics"))
    ckpt_dir = str(cfg.get_output_dir("checkpoints"))

    summary  = _load_json_safe(str(Path(proc_dir) / "data_summary.json"))
    tm_met   = _load_json_safe(str(Path(met_dir) / "temporal_model_metrics.json"))
    rl_met   = _load_json_safe(str(Path(met_dir) / "rl_test_metrics.json"))

    # ── Status row ─────────────────────────────────────────────────────────
    data_ready  = summary is not None
    model_ready = (Path(ckpt_dir) / "temporal_model_best.pt").exists()
    rl_found, rl_ckpt_name = _detect_rl_checkpoint(ckpt_dir)
    all_ready   = data_ready and model_ready and rl_found

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Prepared",  "✅ Ready"     if data_ready  else "❌ Missing")
    c2.metric("LSTM Model",     "✅ Trained"   if model_ready else "❌ Not Trained")
    c3.metric("RL Agent",
              f"✅ {rl_ckpt_name}" if rl_found else "❌ Not Trained")
    c4.metric("System Status",
              "✅ All Systems Go" if all_ready else "⚠️ Partial")

    if rl_found and not (Path(ckpt_dir) / "dqn_final.pt").exists():
        st.info(
            f"RL checkpoint found: **{rl_ckpt_name}** — training may still be in progress. "
            "Run `train_end_to_end.py` to complete, or use `--eval-only` to evaluate now."
        )

    st.markdown("---")

    # ── Data summary ──────────────────────────────────────────────────────
    if summary:
        st.markdown("### 📦 Dataset Summary")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Train Windows", f"{summary['windows']['train']:,}")
            st.metric("Val Windows",   f"{summary['windows']['val']:,}")
            st.metric("Test Windows",  f"{summary['windows']['test']:,}")
        with c2:
            st.metric("Feature Dim",  summary["feature_dim"])
            st.metric("Window Size",  summary["window_size"])
            st.metric("Channels",     summary["n_channels"])
        with c3:
            det = summary.get("deterioration_rate", {})
            st.metric("Det. Rate (Train)", f"{det.get('train', 0):.1%}")
            st.metric("Det. Rate (Val)",   f"{det.get('val',   0):.1%}")
            st.metric("Det. Rate (Test)",  f"{det.get('test',  0):.1%}")
        with st.expander("Signal columns used"):
            st.write(summary.get("signal_cols", []))

    # ── LSTM metrics ──────────────────────────────────────────────────────
    if tm_met:
        st.markdown("### 🧠 Temporal Model Performance")
        clf = tm_met.get("classification", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{clf.get('precision',0):.3f}")
        c2.metric("Recall",    f"{clf.get('recall',   0):.3f}")
        c3.metric("F1",        f"{clf.get('f1',       0):.3f}")
        c4.metric("AUROC",     f"{clf.get('auroc',    0):.3f}")

    # ── RL metrics ────────────────────────────────────────────────────────
    if rl_met:
        st.markdown("### 🚨 RL Alert Agent Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision",        f"{rl_met.get('precision',          0):.3f}")
        c2.metric("Recall",           f"{rl_met.get('recall',             0):.3f}")
        c3.metric("F1",               f"{rl_met.get('f1_score',           0):.3f}")
        c4.metric("False Alarm Rate", f"{rl_met.get('false_alarm_rate',   0):.3f}")

    if not (summary or tm_met or rl_met):
        st.info(
            "No pipeline outputs found yet. Run steps in order:\n\n"
            "```\npython -m src.pipelines.prepare_data\n"
            "python -m src.pipelines.train_temporal\n"
            "python -m src.pipelines.train_end_to_end --fast\n```"
        )


def page_data_explorer():
    st.markdown("# 📊 Data Explorer")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    proc_dir = str(cfg.get_output_dir("processed_data"))
    df       = _load_cleaned_df(proc_dir)
    if df is None:
        st.warning("No cleaned data found. Run `prepare_data.py` first."); return

    st.markdown(
        f"**{len(df):,} samples** across "
        f"**{df['dataset_name'].nunique()}** datasets, "
        f"**{df['patient_id'].nunique()}** patients"
    )
    c1, c2 = st.columns(2)
    with c1:
        ds_f = st.multiselect("Dataset", df["dataset_name"].unique().tolist(),
                              default=df["dataset_name"].unique().tolist())
    with c2:
        det_f = st.multiselect("Deterioration label", [0, 1], default=[0, 1])

    view = df[df["dataset_name"].isin(ds_f) & df["deterioration"].isin(det_f)]
    st.markdown(f"Showing **{len(view):,}** rows")
    st.dataframe(view.head(500), use_container_width=True)

    import plotly.express as px
    bal = view.groupby(["dataset_name","deterioration"]).size().reset_index(name="count")
    fig = px.bar(bal, x="dataset_name", y="count", color="deterioration",
                 barmode="group", template="plotly_dark",
                 title="Sample Distribution by Dataset and Label",
                 color_discrete_map={0:"#0dcaf0", 1:"#dc3545"})
    st.plotly_chart(fig, use_container_width=True)


def page_signal_viewer():
    st.markdown("# 🔍 Signal Viewer")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    proc_dir = str(cfg.get_output_dir("processed_data"))
    df       = _load_cleaned_df(proc_dir)
    if df is None:
        st.warning("No cleaned data found. Run `prepare_data.py` first."); return

    c1, c2 = st.columns(2)
    with c1:
        patient = st.selectbox("Patient", sorted(df["patient_id"].unique()))
    with c2:
        sess_opts = sorted(df[df["patient_id"] == patient]["session_id"].unique())
        session = st.selectbox("Session", sess_opts)

    sess_df = (df[(df["patient_id"] == patient) & (df["session_id"] == session)]
               .sort_values("timestamp").head(2000))
    sig_cols = [c for c in ["ecg","ppg","respiration","temperature",
                             "heart_rate","spo2","acc_x","acc_y","acc_z"]
                if c in sess_df.columns]
    selected = st.multiselect("Signals to display", sig_cols, default=sig_cols[:4])
    if not selected:
        st.info("Select at least one signal."); return

    fig = plot_signals(
        sess_df["timestamp"].to_numpy(),
        {c: sess_df[c].to_numpy() for c in selected},
        title=f"Patient {patient} | Session {session}",
    )
    st.plotly_chart(fig, use_container_width=True)

    det = sess_df["deterioration"].to_numpy()
    n_onsets = int(np.sum(np.diff(det.astype(int), prepend=0) == 1))
    if n_onsets:
        st.warning(f"⚠️ {n_onsets} deterioration onset(s) detected in this session.")
    else:
        st.success("✅ No deterioration events in this session.")


def page_model_predictions():
    st.markdown("# 🧠 Temporal Model Predictions")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg     = _get_config()
    met_dir = str(cfg.get_output_dir("metrics"))
    metrics = _load_json_safe(str(Path(met_dir) / "temporal_model_metrics.json"))
    if metrics is None:
        st.warning("No model metrics found. Run `train_temporal.py` first."); return

    hist = metrics.get("training_history", {})
    if hist:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        fig = make_subplots(1, 2, subplot_titles=["Loss Curve", "F1 Score"])
        eps = list(range(1, len(hist.get("train_loss", [])) + 1))
        fig.add_trace(go.Scatter(x=eps, y=hist.get("train_loss",[]),
                                 name="Train Loss", line=dict(color="#00b4d8")), row=1, col=1)
        fig.add_trace(go.Scatter(x=eps, y=hist.get("val_loss",[]),
                                 name="Val Loss", line=dict(color="#f77f00",dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=eps, y=hist.get("val_f1",[]),
                                 name="Val F1", line=dict(color="#28a745")), row=1, col=2)
        fig.update_layout(template="plotly_dark", height=350, title="Training History")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Classification Metrics")
        for k, v in metrics.get("classification", {}).items():
            st.metric(k.replace("_"," ").title(), f"{v:.4f}")
    with c2:
        st.markdown("### Regression Metrics")
        for k, v in metrics.get("regression", {}).items():
            st.metric(k.upper(), f"{v:.5f}")


def page_alert_decisions():
    st.markdown("# 🚨 Alert Decision Analysis")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    met_dir  = str(cfg.get_output_dir("metrics"))
    ckpt_dir = str(cfg.get_output_dir("checkpoints"))
    rl_met   = _load_json_safe(str(Path(met_dir) / "rl_test_metrics.json"))
    rl_found, rl_name = _detect_rl_checkpoint(ckpt_dir)

    if rl_met is None:
        if rl_found:
            st.info(
                f"Checkpoint **{rl_name}** found but evaluation not yet run.\n\n"
                "Run: `python -m src.pipelines.train_end_to_end --eval-only`"
            )
        else:
            st.warning("No RL metrics found. Run `train_end_to_end.py` first.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (k, label) in zip(
        [c1,c2,c3,c4,c5],
        [("precision","Precision"),("recall","Recall"),("f1_score","F1"),
         ("false_alarm_rate","False Alarm"),("early_detection_rate","Early Detection")]
    ):
        col.metric(label, f"{rl_met.get(k, 0):.3f}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        fig = plot_confusion_matrix(rl_met.get("confusion_matrix", [[0,0],[0,0]]))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = plot_action_distribution(rl_met.get("action_distribution", {}))
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Avg Detection Delay",  f"{rl_met.get('avg_detection_delay',0):.1f} steps")
    c2.metric("Total Cumulative Reward", f"{rl_met.get('total_reward',0):.2f}")


def page_rl_training():
    st.markdown("# 📈 RL Training Curves")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    ckpt_dir = str(cfg.get_output_dir("checkpoints"))
    rl_found, rl_name = _detect_rl_checkpoint(ckpt_dir)
    history  = _load_json_safe(str(Path(ckpt_dir) / "rl_history.json"))

    if not rl_found:
        st.warning("No RL checkpoint found. Run `train_end_to_end.py` first.")
        return

    # Show checkpoint status even if history isn't saved yet
    st.success(f"✅ RL checkpoint found: **{rl_name}**")

    if history is None:
        st.info("Training history (rl_history.json) not yet written. "
                "It is saved at the end of training.")
        return

    n_eps = len(history.get("episode_rewards", []))
    st.markdown(f"Trained for **{n_eps}** episodes")

    # Check if training completed
    cfg_rl = _get_config().rl
    max_ep = cfg_rl.get("dqn", {}).get("max_episodes", 40)
    if n_eps < max_ep:
        st.info(f"Training was stopped early or is in progress ({n_eps}/{max_ep} episodes). "
                f"Best checkpoint: `{rl_name}`")

    fig = plot_training_curves(history)
    st.plotly_chart(fig, use_container_width=True)

    # Episode stats
    rewards = history.get("episode_rewards", [])
    if rewards:
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Episode Reward",  f"{max(rewards):+.3f}")
        c2.metric("Final Episode Reward", f"{rewards[-1]:+.3f}")
        c3.metric("Mean Reward",          f"{float(np.mean(rewards)):+.3f}")

    with st.expander("Raw history (first 20 episodes)"):
        st.json({k: v[:20] for k, v in history.items() if k != "alert_counts"})


# ── NEW PAGE: Patient Risk Score Trend ────────────────────────────────────────

def page_risk_score_trend():
    st.markdown("# 📉 Patient Risk Score Trend")
    st.markdown(
        "Visualises deterioration probability and alert escalation over time "
        "for a selected patient session, using the trained LSTM + DQN pipeline."
    )
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    proc_dir = str(cfg.get_output_dir("processed_data"))
    ckpt_dir = str(cfg.get_output_dir("checkpoints"))

    rl_found, rl_name = _detect_rl_checkpoint(ckpt_dir)
    if not (Path(ckpt_dir) / "temporal_model_best.pt").exists():
        st.warning("LSTM model not trained. Run `train_temporal.py` first.")
        return

    test_data = _load_windows(proc_dir, "test")
    test_meta = _load_meta(proc_dir, "test")
    if test_data is None or test_meta is None:
        st.warning("Test data not found. Run `prepare_data.py` first.")
        return

    with st.spinner("Loading model components …"):
        components, err = _load_inference_components()
    if err:
        st.error(f"Could not load models: {err}")
        return

    X_test = test_data["X"]
    y_test = test_data["y"]

    # Build session list
    sessions = {}
    for i, m in enumerate(test_meta):
        sid = m.get("session_id", str(i))
        if sid not in sessions:
            sessions[sid] = {"idxs": [], "meta": m}
        sessions[sid]["idxs"].append(i)

    if not sessions:
        st.warning("No test sessions available."); return

    c1, c2 = st.columns([2, 1])
    with c1:
        selected_sess = st.selectbox("Patient Session", list(sessions.keys()))
    with c2:
        n_show = st.slider("Windows", 20, min(300, len(sessions[selected_sess]["idxs"])), 80)

    idxs = sorted(sessions[selected_sess]["idxs"])[:n_show]
    meta = sessions[selected_sess]["meta"]

    if st.button("▶ Compute Risk Trend", type="primary"):
        from src.pipelines.inference import run_inference_on_session
        with st.spinner("Running inference …"):
            result = run_inference_on_session(
                windows=X_test[idxs],
                labels=y_test[idxs],
                meta=meta,
                components=components,
            )

        actions   = result["actions"]
        det_probs = result["det_probs"]
        labels    = result["labels"]
        ts        = result["timestamps"]

        ALERT_NAMES_D  = ["No Alert","Low Alert","Medium Alert","High Alert","Critical Alert"]
        ALERT_COLORS_D = ["#6c757d","#0dcaf0","#ffc107","#fd7e14","#dc3545"]

        # ── Summary metrics ───────────────────────────────────────────────
        last_a     = int(actions[-1])
        peak_prob  = float(det_probs.max())
        mean_prob  = float(det_probs.mean())
        pct_alert  = float((actions > 0).mean())

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>"
            f"<span style='color:{ALERT_COLORS_D[last_a]}'>{ALERT_NAMES_D[last_a]}</span></div>"
            f"<div class='metric-label'>Final Alert Level</div></div>",
            unsafe_allow_html=True,
        )
        c2.metric("Peak Det. Probability", f"{peak_prob:.1%}")
        c3.metric("Mean Det. Probability", f"{mean_prob:.1%}")
        c4.metric("Steps with Alert",      f"{pct_alert:.1%}")

        st.markdown("---")

        # ── Risk score trend chart ────────────────────────────────────────
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            subplot_titles=[
                "Deterioration Probability (Risk Score)",
                "Alert Level Over Time",
                "Ground Truth Label",
            ],
            vertical_spacing=0.07,
            row_heights=[0.45, 0.35, 0.20],
        )

        # Row 1 — Risk score (filled area)
        fig.add_trace(
            go.Scatter(
                x=ts, y=det_probs, mode="lines", fill="tozeroy",
                fillcolor="rgba(220,53,69,0.18)",
                line=dict(color="#dc3545", width=2),
                name="Risk Score",
            ),
            row=1, col=1,
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="#ffc107",
                      annotation_text="Threshold 0.5",
                      annotation_position="bottom right",
                      row=1, col=1)

        # Shade deterioration ground-truth windows red
        det_mask = labels == 1
        if det_mask.any():
            det_indices = np.where(det_mask)[0]
            for run_start in det_indices[np.where(np.diff(det_indices, prepend=-2) > 1)[0]]:
                run_end_candidates = det_indices[det_indices >= run_start]
                run_end = run_end_candidates[-1] if len(run_end_candidates) else run_start
                fig.add_vrect(
                    x0=ts[run_start], x1=ts[min(run_end, len(ts)-1)],
                    fillcolor="rgba(220,53,69,0.10)", line_width=0,
                    row=1, col=1,
                )

        # Row 2 — Alert level (coloured markers)
        for level, color in enumerate(ALERT_COLORS_D):
            mask = actions == level
            if mask.any():
                fig.add_trace(
                    go.Scatter(
                        x=ts[mask], y=np.full(mask.sum(), level),
                        mode="markers",
                        marker=dict(color=color, size=7, symbol="circle"),
                        name=ALERT_NAMES_D[level],
                    ),
                    row=2, col=1,
                )
        fig.update_yaxes(
            tickvals=list(range(5)),
            ticktext=ALERT_NAMES_D,
            row=2, col=1,
        )

        # Row 3 — Ground truth
        fig.add_trace(
            go.Scatter(
                x=ts, y=labels, mode="lines", fill="tozeroy",
                fillcolor="rgba(220,53,69,0.25)",
                line=dict(color="#dc3545", width=1),
                name="Deterioration GT",
            ),
            row=3, col=1,
        )

        fig.update_layout(
            height=600,
            template="plotly_dark",
            title=f"Risk Score Trend — Session {selected_sess}",
            showlegend=True,
            legend=dict(orientation="h", y=-0.08),
            margin=dict(l=50, r=20, t=60, b=60),
        )
        fig.update_xaxes(title_text="Step", row=3, col=1)
        st.plotly_chart(fig, use_container_width=True)

        # ── Alert escalation timeline ─────────────────────────────────────
        st.markdown("### Alert Escalation Pattern")
        escalations = np.diff(actions.astype(int), prepend=actions[0])
        c1, c2, c3 = st.columns(3)
        c1.metric("Escalations (↑)",   int(np.sum(escalations > 0)))
        c2.metric("De-escalations (↓)", int(np.sum(escalations < 0)))
        c3.metric("Steady state (→)",   int(np.sum(escalations == 0)))

        # ── Per-alert-level risk stats ────────────────────────────────────
        st.markdown("### Mean Risk Score by Alert Level")
        risk_by_alert = {}
        for level in range(5):
            mask = actions == level
            if mask.any():
                risk_by_alert[ALERT_NAMES_D[level]] = float(det_probs[mask].mean())

        import plotly.express as px
        if risk_by_alert:
            fig2 = px.bar(
                x=list(risk_by_alert.keys()),
                y=list(risk_by_alert.values()),
                color=list(risk_by_alert.keys()),
                color_discrete_sequence=ALERT_COLORS_D,
                labels={"x": "Alert Level", "y": "Mean Risk Score"},
                title="Mean Deterioration Probability per Alert Level",
                template="plotly_dark",
            )
            fig2.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig2, use_container_width=True)


def page_live_inference():
    st.markdown("# 🧪 Live Inference Demo")
    st.markdown("Run the full pipeline on a real patient session from the test set.")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return

    cfg      = _get_config()
    proc_dir = str(cfg.get_output_dir("processed_data"))

    with st.spinner("Loading model components …"):
        components, err = _load_inference_components()
    if err:
        st.error(f"Could not load components: {err}\n\nRun the full pipeline first.")
        return

    test_data = _load_windows(proc_dir, "test")
    test_meta = _load_meta(proc_dir, "test")
    if test_data is None or test_meta is None:
        st.warning("Test data not found. Run `prepare_data.py` first.")
        return

    X_test = test_data["X"]
    y_test = test_data["y"]

    sessions = {}
    for i, m in enumerate(test_meta):
        sid = m.get("session_id", str(i))
        if sid not in sessions:
            sessions[sid] = {"idxs": [], "meta": m}
        sessions[sid]["idxs"].append(i)

    if not sessions:
        st.warning("No sessions in test set."); return

    selected_sess = st.selectbox("Select patient session", list(sessions.keys()))
    info  = sessions[selected_sess]
    idxs  = sorted(info["idxs"])
    n_show = st.slider("Windows to process", 20, min(200, len(idxs)), 50)
    idxs   = idxs[:n_show]

    if st.button("▶ Run Inference", type="primary"):
        from src.pipelines.inference import run_inference_on_session
        with st.spinner("Running …"):
            result = run_inference_on_session(
                windows=X_test[idxs],
                labels=y_test[idxs],
                meta=info["meta"],
                components=components,
            )

        ALERT_NAMES_D  = ["No Alert","Low Alert","Medium Alert","High Alert","Critical Alert"]
        ALERT_COLORS_D = ["#6c757d","#0dcaf0","#ffc107","#fd7e14","#dc3545"]
        ALERT_CSS      = ["alert-none","alert-low","alert-medium","alert-high","alert-critical"]

        last_action = int(result["actions"][-1])
        last_det    = float(result["det_probs"][-1])

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"<div class='metric-card'><div class='metric-value "
                f"{ALERT_CSS[last_action]}'>{ALERT_NAMES_D[last_action]}</div>"
                f"<div class='metric-label'>Current Alert Level</div></div>",
                unsafe_allow_html=True,
            )
        c2.metric("Deterioration Probability", f"{last_det:.1%}")
        c3.metric("Steps Processed", len(result["actions"]))

        st.markdown("---")
        fig = plot_alert_timeline(
            result["timestamps"], result["actions"], result["labels"]
        )
        st.plotly_chart(fig, use_container_width=True)

        import plotly.graph_objects as go
        fig_dp = go.Figure()
        fig_dp.add_trace(go.Scatter(
            x=result["timestamps"], y=result["det_probs"],
            mode="lines", fill="tozeroy", fillcolor="rgba(220,53,69,0.2)",
            line=dict(color="#dc3545", width=2), name="Det. Probability",
        ))
        fig_dp.add_hline(y=0.5, line_dash="dash", line_color="#ffc107",
                         annotation_text="Threshold")
        fig_dp.update_layout(
            template="plotly_dark", height=260,
            title="Deterioration Probability Over Time",
            xaxis_title="Step", yaxis_title="Probability",
        )
        st.plotly_chart(fig_dp, use_container_width=True)

        from collections import Counter
        dist = Counter(result["actions"].tolist())
        fig_ad = plot_action_distribution(
            {ALERT_NAMES_D[k]: v for k, v in sorted(dist.items())}
        )
        st.plotly_chart(fig_ad, use_container_width=True)


def page_configuration():
    st.markdown("# ⚙️ Configuration")
    if not IMPORTS_OK: st.error(IMPORT_ERROR); return
    cfg  = _get_config()
    tabs = st.tabs(["Paths", "Preprocessing", "Model", "RL"])
    with tabs[0]: st.json(dict(cfg.paths))
    with tabs[1]:
        try:
            st.json(cfg.preproc.to_dict())
        except Exception:
            st.json(str(cfg.preproc))
    with tabs[2]: st.json(dict(cfg.model))
    with tabs[3]: st.json(dict(cfg.rl))


def page_explanation():
    st.markdown("# 📖 Project Explanation")
    st.markdown("""
## What does this project do?

This system **continuously monitors physiological signals** from wearable sensors
(ECG, PPG, respiration, temperature, accelerometer) and clinical sensors
(SpO₂, heart rate, blood pressure) to detect patient deterioration **early** —
before it becomes life-threatening.

---

## Why Reinforcement Learning?

Traditional threshold-based alert systems have two major problems:
1. **Too many false alarms** → alarm fatigue in clinical staff → ignored alerts
2. **Too many missed events** → patient harm

RL learns a *policy* — a decision rule — that balances these tradeoffs.
The **reward function** directly encodes clinical priorities:
- ✅ Raise the right alert at the right time → **positive reward**
- ⚠️ False alarm → **penalty** (proportional to alert level)
- ❌ Missed deterioration → **large negative reward**

Over training episodes, the agent learns when to suppress unnecessary alarms
and when to escalate.

---

## How do the three components work together?

```
Raw Signals → Preprocessing → Windowing → Feature Extraction
                                                     │
                                            LSTM Predictor
                                         (predicts future state)
                                                     │
                               [Current Features] + [Predicted Features]
                                               + [Patient Profile]
                                                     │
                                           Personalised State Vector
                                                     │
                                               DQN Agent
                                                     │
                              Alert Decision: No / Low / Medium / High / Critical
```

### 1. Temporal Prediction (LSTM)
An LSTM model takes a **sequence of recent feature windows** and predicts
the patient's physiological state in the **next time window**.
This gives the RL agent *foresight* — it can anticipate deterioration.

### 2. Personalisation
Each patient's **baseline profile** (gender, baseline HR, risk score) is
concatenated with physiological features. The agent learns to interpret signals
relative to that patient's normal — not a population average.

### 3. Alert Decision (DQN)
The Deep Q-Network selects one of 5 alert levels at each step, trained using
**experience replay** and a **target network** (Double DQN architecture).

---

## Datasets Used

| Dataset | Type | Signals |
|---------|------|---------|
| WESAD | Wearable (lab) | ECG, BVP, Respiration, Temp, ACC |
| PPG-DaLiA | Wearable (field) | ECG, BVP, Respiration, Temp, ACC |
| MIMIC-III | ICU Clinical | HR, SpO₂, BP, RR, Temp |
| VitalDB | Surgical | HR, SpO₂, BP, ECG, Pleth |

---

## Evaluation Strategy

Since ground-truth deterioration labels differ by dataset
(stress labels in wearable data; mortality/instability in clinical data),
we use a **unified binary deterioration indicator**:
- WESAD: stress condition (label = 2)
- PPG-DaLiA: high-effort activity (cycling, stairs)
- MIMIC-III: in-hospital mortality flag
- VitalDB: intraoperative instability proxy
    """)


# ── Router ────────────────────────────────────────────────────────────────────

def main():
    page = sidebar()
    if   page == "🏠 Overview":             page_overview()
    elif page == "📊 Data Explorer":        page_data_explorer()
    elif page == "🔍 Signal Viewer":        page_signal_viewer()
    elif page == "🧠 Model Predictions":    page_model_predictions()
    elif page == "🚨 Alert Decisions":      page_alert_decisions()
    elif page == "📈 RL Training":          page_rl_training()
    elif page == "📉 Risk Score Trend":     page_risk_score_trend()
    elif page == "🧪 Live Inference":       page_live_inference()
    elif page == "⚙️ Configuration":        page_configuration()
    elif page == "📖 Project Explanation":  page_explanation()


if __name__ == "__main__":
    main()
