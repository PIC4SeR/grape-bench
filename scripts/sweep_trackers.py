#!/usr/bin/env python
"""Grid sweep over tracker parameters: track + evaluate every combination,
appending to runs/eval/<name>/sweep_metrics.csv (ARCHITECTURE.md §4.5, §8).
No library change needed to add a tracker to the grid — see configs/sweep/.

    scripts/sweep_trackers.py --config configs/sweep/tracker_grid_example.yaml \\
        --weights runs/train/yolo11s_vineyard_baseline/weights/best.pt \\
        --source-dir /media/data/giorgio-audrito/videos \\
        --gt runs/gt/run1_2026_03_27_cam0 \\
        --name bytetrack_sweep_v1
"""

from __future__ import annotations

import argparse
import itertools
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from segtrack.config import dump_resolved, load_config
from segtrack.eval.trackeval_adapter import evaluate
from segtrack.paths import run_dir
from segtrack.track.runner import run_tracking
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)


def _grid_combinations(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep tracker parameters across a grid.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path, help="directory of <sequence>.mp4 files")
    parser.add_argument("--gt", action="append", type=Path, default=[], help="runs/gt/<sequence> (repeatable)")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    sweep_cfg = load_config(args.config)
    base_tracker_cfg = load_config(sweep_cfg["tracker"])
    sequences = sweep_cfg["sequences"]
    combos = _grid_combinations(sweep_cfg.get("grid", {}))

    out_dir = run_dir("eval", args.name)
    sweep_rows = []

    for i, combo in enumerate(combos):
        tracker_cfg = {**base_tracker_cfg, **combo}
        run_name = f"{sweep_cfg['train_run']}_sweep{i:03d}"
        logger.info("combo %d/%d: %s", i + 1, len(combos), combo)

        track_run_dirs = []
        for seq in sequences:
            seq_out_dir = run_dir("track", f"{run_name}/{seq}")
            dump_resolved(tracker_cfg, seq_out_dir, extra={"weights": str(args.weights), "sweep_combo": combo})

            with tempfile.TemporaryDirectory() as tmp:
                tracker_path = Path(tmp) / "tracker.yaml"
                with open(tracker_path, "w") as f:
                    yaml.safe_dump(tracker_cfg, f)
                source = args.source_dir / f"{seq}.mp4"
                run_tracking(args.weights, source, tracker_path, seq_out_dir, sequence_name=seq)
            track_run_dirs.append(seq_out_dir)

        if args.gt:
            metrics = evaluate(args.gt, track_run_dirs, out_dir / f"_combo{i:03d}")
            for key, value in combo.items():
                metrics[key] = value
            sweep_rows.append(metrics)

    if sweep_rows:
        sweep_path = out_dir / "sweep_metrics.csv"
        pd.concat(sweep_rows, ignore_index=True).to_csv(sweep_path, index=False)
        logger.info("wrote sweep results to %s", sweep_path)


if __name__ == "__main__":
    main()
