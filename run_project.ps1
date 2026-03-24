# run_project.ps1
# ──────────────────────────────────────────────────────────────────────
# Windows PowerShell runner for the Patient Deterioration project.
#
# Usage (from project root in PowerShell):
#   .\run_project.ps1 setup
#   .\run_project.ps1 prepare
#   .\run_project.ps1 train_model
#   .\run_project.ps1 train_rl
#   .\run_project.ps1 dashboard
#   .\run_project.ps1 all
# ──────────────────────────────────────────────────────────────────────

param(
    [Parameter(Position=0)]
    [string]$Command = "help",

    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$ExtraArgs
)

$VENV  = ".venv"
$PY    = "$VENV\Scripts\python.exe"
$STLIT = "$VENV\Scripts\streamlit.exe"

function Info  { param($msg) Write-Host "[INFO]  $msg" -ForegroundColor Green }
function Warn  { param($msg) Write-Host "[WARN]  $msg" -ForegroundColor Yellow }
function Error { param($msg) Write-Host "[ERROR] $msg" -ForegroundColor Red; exit 1 }

function Setup {
    Info "Creating virtual environment ..."
    python -m venv $VENV
    Info "Upgrading pip ..."
    & $PY -m pip install --upgrade pip
    Info "Installing requirements ..."
    & $PY -m pip install -r requirements.txt
    Info "Setup complete"
}

function Prepare {
    Info "Phase 1: Data preparation ..."
    & $PY -m src.pipelines.prepare_data @ExtraArgs
    Info "Data preparation complete"
}

function TrainModel {
    Info "Phase 2: Training temporal model ..."
    & $PY -m src.pipelines.train_temporal
    Info "Temporal model training complete"
}

function TrainRL {
    Info "Phase 3: Training RL agent ..."
    & $PY -m src.pipelines.train_end_to_end
    Info "RL training complete"
}

function Dashboard {
    Info "Launching Streamlit dashboard on http://localhost:8501 ..."
    & $STLIT run app/dashboard.py `
        --server.port 8501 `
        --server.headless false `
        --theme.base dark
}

function All {
    Setup; Prepare; TrainModel; TrainRL; Dashboard
}

switch ($Command) {
    "setup"       { Setup }
    "prepare"     { Prepare }
    "train_model" { TrainModel }
    "train_rl"    { TrainRL }
    "dashboard"   { Dashboard }
    "all"         { All }
    default {
        Write-Host "Usage: .\run_project.ps1 {setup|prepare|train_model|train_rl|dashboard|all}"
        Write-Host "Optional prepare args: --datasets wesad ppg_dalia mimic3 vitaldb"
    }
}
