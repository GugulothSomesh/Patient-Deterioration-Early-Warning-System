#!/usr/bin/env bash
# run_project.sh
# ──────────────────────────────────────────────────────────────────────
# One-stop runner for the Patient Deterioration Monitoring project.
# Usage:
#   bash run_project.sh setup          # create venv + install deps
#   bash run_project.sh prepare        # Phase 1: data prep
#   bash run_project.sh train_model    # Phase 2: LSTM training
#   bash run_project.sh train_rl       # Phase 3: RL training
#   bash run_project.sh dashboard      # Launch Streamlit dashboard
#   bash run_project.sh all            # Run all steps sequentially
# ──────────────────────────────────────────────────────────────────────

set -e

VENV_DIR=".venv"
PYTHON="${VENV_DIR}/bin/python"

# ── Colours ───────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

cmd="${1:-help}"

setup() {
    info "Creating virtual environment in ${VENV_DIR}/ ..."
    python3 -m venv "${VENV_DIR}"
    info "Upgrading pip ..."
    "${PYTHON}" -m pip install --upgrade pip
    info "Installing requirements ..."
    "${PYTHON}" -m pip install -r requirements.txt
    info "Setup complete ✓"
}

prepare() {
    info "Phase 1: Data preparation ..."
    "${PYTHON}" -m src.pipelines.prepare_data "${@:2}"
    info "Data preparation complete ✓"
}

train_model() {
    info "Phase 2: Training temporal model ..."
    "${PYTHON}" -m src.pipelines.train_temporal
    info "Temporal model training complete ✓"
}

train_rl() {
    info "Phase 3: Training RL agent ..."
    "${PYTHON}" -m src.pipelines.train_end_to_end
    info "RL training complete ✓"
}

dashboard() {
    info "Launching Streamlit dashboard ..."
    "${VENV_DIR}/bin/streamlit" run app/dashboard.py \
        --server.port 8501 \
        --server.headless false \
        --theme.base dark
}

all() {
    setup
    prepare
    train_model
    train_rl
    info "All steps complete. Launching dashboard ..."
    dashboard
}

case "$cmd" in
    setup)       setup ;;
    prepare)     prepare "$@" ;;
    train_model) train_model ;;
    train_rl)    train_rl ;;
    dashboard)   dashboard ;;
    all)         all ;;
    *)
        echo "Usage: bash run_project.sh {setup|prepare|train_model|train_rl|dashboard|all}"
        echo "Optional prepare args: --datasets wesad ppg_dalia mimic3 vitaldb"
        ;;
esac
