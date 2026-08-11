#!/usr/bin/env bash
# Creates the project venv and installs the editable package + Jupyter kernel.
#
# --system-site-packages lets ROS's system OpenCV (cv2 4.6.0 under
# /usr/lib/python3/dist-packages) stay importable inside the venv while
# torch/ultralytics/opencv-python install *into* the venv rather than
# shadowing the system install (see ARCHITECTURE.md §9).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "[setup_env] creating venv at $VENV_DIR"
    python3 -m venv --system-site-packages "$VENV_DIR"
fi

PIP="$VENV_DIR/bin/pip"
PYTHON="$VENV_DIR/bin/python"

echo "[setup_env] upgrading pip"
"$PIP" install --upgrade pip

echo "[setup_env] installing requirements.txt"
"$PIP" install -r "$REPO_ROOT/requirements.txt"

echo "[setup_env] installing segtrack in editable mode"
"$PIP" install -e "$REPO_ROOT"

echo "[setup_env] registering Jupyter kernel 'segtrack'"
"$PYTHON" -m ipykernel install --user --name segtrack --display-name "segtrack (.venv)"

if command -v nbstripout >/dev/null 2>&1 || [ -x "$VENV_DIR/bin/nbstripout" ]; then
    echo "[setup_env] installing nbstripout git filter"
    (cd "$REPO_ROOT" && "$VENV_DIR/bin/nbstripout" --install)
fi

echo "[setup_env] done. Activate with: source $VENV_DIR/bin/activate"
