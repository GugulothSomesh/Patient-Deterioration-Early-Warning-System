# src/evaluation/plots.py
"""
Evaluation Plot Helpers (Plotly-based)
======================================
Returns plotly Figure objects consumed directly by Streamlit.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


ALERT_COLORS = {
    0: "#6c757d",   # no alert — grey
    1: "#0dcaf0",   # low      — cyan
    2: "#ffc107",   # medium   — amber
    3: "#fd7e14",   # high     — orange
    4: "#dc3545",   # critical — red
}
ALERT_NAMES = ["No Alert", "Low", "Medium", "High", "Critical"]


# ── Signal viewer ─────────────────────────────────────────────────────────────

def plot_signals(
    timestamps: np.ndarray,
    signals:    Dict[str, np.ndarray],
    title:      str = "Physiological Signals",
) -> go.Figure:
    """Multi-panel signal viewer."""
    sig_names = [s for s in signals if signals[s] is not None and len(signals[s]) > 0]
    n = len(sig_names)
    if n == 0:
        return go.Figure()

    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        subplot_titles=sig_names, vertical_spacing=0.03)
    for i, name in enumerate(sig_names, start=1):
        arr = np.array(signals[name], dtype=float)
        fig.add_trace(
            go.Scatter(x=timestamps, y=arr, mode="lines",
                       name=name, line=dict(width=1)),
            row=i, col=1
        )
    fig.update_layout(
        height=max(200 * n, 400),
        title_text=title,
        showlegend=False,
        template="plotly_dark",
        margin=dict(l=50, r=20, t=60, b=30),
    )
    return fig


# ── Prediction vs actual ──────────────────────────────────────────────────────

def plot_prediction_vs_actual(
    actual:    np.ndarray,
    predicted: np.ndarray,
    label:     str = "Feature",
    title:     str = "Prediction vs Actual",
) -> go.Figure:
    x = np.arange(len(actual))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=actual,    mode="lines",
                             name="Actual",    line=dict(color="#00b4d8", width=2)))
    fig.add_trace(go.Scatter(x=x, y=predicted, mode="lines",
                             name="Predicted", line=dict(color="#f77f00",
                                                         width=2, dash="dash")))
    fig.update_layout(
        title=title, xaxis_title="Step", yaxis_title=label,
        template="plotly_dark", height=320,
    )
    return fig


# ── Alert timeline ────────────────────────────────────────────────────────────

def plot_alert_timeline(
    timestamps: np.ndarray,
    actions:    np.ndarray,
    labels:     np.ndarray,
    title:      str = "Alert Decisions vs Ground Truth",
) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["Alert Level", "Deterioration Label"],
                        vertical_spacing=0.1)

    # Alert markers coloured by level
    for level, color in ALERT_COLORS.items():
        mask = actions == level
        if mask.any():
            fig.add_trace(
                go.Scatter(
                    x=timestamps[mask], y=actions[mask],
                    mode="markers",
                    marker=dict(color=color, size=5, symbol="circle"),
                    name=ALERT_NAMES[level],
                ),
                row=1, col=1,
            )
    fig.update_yaxes(tickvals=list(range(5)), ticktext=ALERT_NAMES, row=1, col=1)

    # Ground truth label
    fig.add_trace(
        go.Scatter(x=timestamps, y=labels, mode="lines", fill="tozeroy",
                   fillcolor="rgba(220,53,69,0.25)",
                   line=dict(color="#dc3545", width=1),
                   name="Deterioration"),
        row=2, col=1,
    )
    fig.update_layout(title=title, height=400,
                      template="plotly_dark",
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ── RL training curves ────────────────────────────────────────────────────────

def plot_training_curves(history: Dict[str, List]) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Episode Reward", "Loss", "Epsilon", "Alert Distribution"],
    )
    eps   = list(range(1, len(history.get("episode_rewards", [])) + 1))

    if "episode_rewards" in history:
        rewards = history["episode_rewards"]
        # Smoothed rewards
        smooth = _smooth(rewards, w=10)
        fig.add_trace(go.Scatter(x=eps, y=rewards, mode="lines",
                                 line=dict(color="#6c757d", width=1), name="Raw"), row=1, col=1)
        fig.add_trace(go.Scatter(x=eps, y=smooth, mode="lines",
                                 line=dict(color="#00b4d8", width=2), name="Smoothed"), row=1, col=1)

    if "losses" in history:
        fig.add_trace(go.Scatter(x=eps, y=history["losses"], mode="lines",
                                 line=dict(color="#f77f00"), name="Loss"), row=1, col=2)

    if "epsilon_trace" in history:
        fig.add_trace(go.Scatter(x=eps, y=history["epsilon_trace"], mode="lines",
                                 line=dict(color="#28a745"), name="Epsilon"), row=2, col=1)

    if "alert_counts" in history:
        totals = np.array(history["alert_counts"]).sum(axis=0)
        fig.add_trace(
            go.Bar(x=ALERT_NAMES, y=totals,
                   marker_color=[ALERT_COLORS[i] for i in range(len(ALERT_NAMES))],
                   name="Alert Counts"),
            row=2, col=2,
        )

    fig.update_layout(height=520, template="plotly_dark",
                      title="RL Training Summary", showlegend=False)
    return fig


# ── Confusion matrix heatmap ──────────────────────────────────────────────────

def plot_confusion_matrix(cm: List[List[int]],
                          labels: List[str] = ["Normal", "Deteriorating"]) -> go.Figure:
    z = np.array(cm)
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        colorscale="Blues",
        text=z, texttemplate="%{text}",
        showscale=True,
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        template="plotly_dark",
        height=320,
    )
    return fig


# ── Action distribution donut ─────────────────────────────────────────────────

def plot_action_distribution(action_dist: Dict[str, int]) -> go.Figure:
    labels = list(action_dist.keys())
    values = list(action_dist.values())
    colors = [ALERT_COLORS[i] for i in range(len(labels))]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.45,
        marker_colors=colors,
    ))
    fig.update_layout(title="Alert Action Distribution",
                      template="plotly_dark", height=320)
    return fig


# ── Helper ────────────────────────────────────────────────────────────────────

def _smooth(arr: List[float], w: int = 10) -> List[float]:
    out = []
    for i in range(len(arr)):
        s = arr[max(0, i - w + 1): i + 1]
        out.append(float(np.mean(s)))
    return out
