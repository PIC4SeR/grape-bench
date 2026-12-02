#!/usr/bin/env bash
# Launch a command in a detached tmux session named after the run, logging
# to runs/logs/<name>.log (ARCHITECTURE.md §7). The venv is activated inside
# the session so a plain `python ...` resolves to .venv/bin/python.
#
#   scripts/tmux_run.sh train_baseline \
#     python scripts/train_seg.py --config configs/train/yolo11n_seg_baseline.yaml \
#       --data configs/data/vineyard_seg.yaml --set epochs=200 --set imgsz=1024
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $(basename "$0") <run_name> <command...>" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"
shift

RUNS_ROOT="${PT_RUNS_ROOT:-$REPO_ROOT/runs}"
LOG_FILE="$RUNS_ROOT/logs/$NAME.log"
mkdir -p "$(dirname "$LOG_FILE")"

if tmux has-session -t "$NAME" 2>/dev/null; then
    echo "tmux session '$NAME' already exists — attach with: tmux attach -t $NAME" >&2
    exit 1
fi

printf -v CMD_STR '%q ' "$@"
INNER="cd $(printf '%q' "$REPO_ROOT") && source .venv/bin/activate && $CMD_STR 2>&1 | tee -a $(printf '%q' "$LOG_FILE")"

tmux new-session -d -s "$NAME" bash -lc "$INNER"

echo "started tmux session '$NAME'"
echo "log:    $LOG_FILE"
echo "attach: tmux attach -t $NAME"
