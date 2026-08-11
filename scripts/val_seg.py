#!/usr/bin/env python
"""Thin CLI: argparse -> load_config -> validate() (ARCHITECTURE.md §5, §8).

    scripts/val_seg.py --weights runs/train/yolo11s_vineyard_baseline/weights/best.pt \\
        --data configs/data/vineyard_seg.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from segtrack.config import load_config
from segtrack.train.trainer import validate
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a YOLO-seg model.")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Ultralytics data.yaml")
    parser.add_argument("--config", type=Path, default=None, help="optional val recipe YAML")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    run_dir = validate(args.weights, args.data, cfg)
    logger.info("validation run written to %s", run_dir)


if __name__ == "__main__":
    main()
