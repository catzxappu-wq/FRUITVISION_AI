#!/usr/bin/env bash
# ==============================================================================
# FRUITVISION AI - Linux / macOS Environment Setup Script
# Run from inside the FRUITVISION_AI directory:
#   chmod +x setup_env.sh && ./setup_env.sh
# ==============================================================================
set -euo pipefail

echo "============================================================"
echo " FRUITVISION AI - Cross-Platform Setup (Linux / macOS)"
echo "============================================================"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

echo "[1/5] Detected Python: $($PYTHON_BIN --version)"

if [ ! -d ".venv" ]; then
  echo "[2/5] Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[2/5] Virtual environment (.venv) already exists."
fi

VENV_PY="./.venv/bin/python"
VENV_PIP="./.venv/bin/pip"

echo "[3/5] Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip --no-cache-dir

echo "[4/5] Installing Python dependencies..."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "      NVIDIA GPU detected; installing CUDA-enabled PyTorch first..."
  "$VENV_PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir
fi
"$VENV_PIP" install -r requirements.txt --no-cache-dir

echo "[5/5] Verifying directory structure & metadata schemas..."
"$VENV_PY" setup_folders.py

echo ""
echo "Setup complete! Start the application anytime with:"
echo "  ./.venv/bin/python run_app.py"
