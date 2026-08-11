#!/usr/bin/env python
"""Thin CLI: argparse -> load_config -> dump_resolved -> run_tracking()
(ARCHITECTURE.md §5, §8). The only GPU consumer downstream of training (§3).

    scripts/run_tracking.py \\
        --weights runs/train/yolo11s_vineyard_baseline/weights/best.pt \\
        --source /media/data/giorgio-audrito/videos/run1_2026_03_27_cam0.mp4 \\
        --tracker configs/track/bytetrack.yaml \\
        --name yolo11s_vineyard_baseline_bytetrack_conf25 \\
        --sequence run1_2026_03_27_cam0
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

from segtrack.config import dump_resolved, load_config
from segtrack.paths import run_dir
from segtrack.track.runner import run_tracking
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO-seg + tracker inference on a video.")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tracker", required=True, type=Path, help="configs/track/*.yaml")
    parser.add_argument("--name", required=True, help="tracking run name, see ARCHITECTURE.md §7")
    parser.add_argument("--sequence", required=True, help="sequence name; also the output subdirectory")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    args = parser.parse_args()

    tracker_cfg = load_config(args.tracker, args.overrides)
    out_dir = run_dir("track", f"{args.name}/{args.sequence}")
    dump_resolved(
        tracker_cfg,
        out_dir,
        extra={"weights": str(args.weights), "source": str(args.source), "tracker_cfg": str(args.tracker)},
    )

    with tempfile.TemporaryDirectory() as tmp:
        resolved_tracker_path = Path(tmp) / args.tracker.name
        with open(resolved_tracker_path, "w") as f:
            yaml.safe_dump(tracker_cfg, f)

        run_tracking(args.weights, args.source, resolved_tracker_path, out_dir, sequence_name=args.sequence)

    logger.info("tracking run written to %s", out_dir)


if __name__ == "__main__":
    main()
