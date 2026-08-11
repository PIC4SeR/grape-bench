#!/usr/bin/env bash
# devcontainer postCreateCommand entry point. Runs once after the workspace
# mount is live (see .devcontainer/devcontainer.json).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[postcreate] setting up segtrack environment"
bash "$REPO_ROOT/scripts/setup_env.sh"

# OpenVINS is built out-of-band, if this project ever vendors it. Its build
# script writes into the bind-mounted workspace at container start (a
# Dockerfile RUN can't, since the mount hides the image layer at that path).
# Not part of this bench; skip cleanly when absent instead of failing.
if [ -f "$REPO_ROOT/scripts/build_openvins_ws.sh" ]; then
    echo "[postcreate] building OpenVINS workspace"
    bash "$REPO_ROOT/scripts/build_openvins_ws.sh"
else
    echo "[postcreate] scripts/build_openvins_ws.sh not present, skipping OpenVINS build"
fi

echo "[postcreate] done"
