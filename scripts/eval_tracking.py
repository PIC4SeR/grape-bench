#!/usr/bin/env python
"""Thin CLI: argparse -> trackeval_adapter.evaluate() (ARCHITECTURE.md §5, §8).

GPU-free — reads GT and tracking-run artifacts only (§3).

    scripts/eval_tracking.py \\
        --gt runs/gt/run1_2026_03_27_cam0 \\
        --track runs/track/yolo11s_vineyard_baseline_bytetrack_conf25/run1_2026_03_27_cam0 \\
        --track runs/track/yolo11s_vineyard_baseline_botsort_reid/run1_2026_03_27_cam0 \\
        --name bytetrack_vs_botsort_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from segtrack.eval.trackeval_adapter import evaluate
from segtrack.paths import run_dir
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score tracking runs against ground truth with TrackEval.")
    parser.add_argument("--gt", required=True, action="append", type=Path, help="runs/gt/<sequence> (repeatable)")
    parser.add_argument(
        "--track", required=True, action="append", type=Path, help="runs/track/<run>/<sequence> (repeatable)"
    )
    parser.add_argument("--name", required=True, help="comparison name, see ARCHITECTURE.md §7")
    parser.add_argument("--domains", nargs="+", default=["box", "mask"], choices=["box", "mask"])
    args = parser.parse_args()

    out_dir = run_dir("eval", args.name)
    df = evaluate(args.gt, args.track, out_dir, domains=tuple(args.domains))
    logger.info("wrote %d rows to %s", len(df), out_dir / "metrics.csv")


if __name__ == "__main__":
    main()
