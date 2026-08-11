#!/usr/bin/env python
"""Thin CLI: argparse -> load_config -> train() (ARCHITECTURE.md §5, §8).

    scripts/train_seg.py --config configs/train/yolo11s_seg_baseline.yaml \\
        --data configs/data/vineyard_seg.yaml --set epochs=200 --set imgsz=1024
"""

from __future__ import annotations

import argparse
from pathlib import Path

from segtrack.config import load_config
from segtrack.train.trainer import train
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLO-seg model.")
    parser.add_argument("--config", required=True, type=Path, help="training recipe YAML")
    parser.add_argument("--data", required=True, type=Path, help="Ultralytics data.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    run_dir = train(cfg, args.data)
    logger.info("training run written to %s", run_dir)


if __name__ == "__main__":
    main()
