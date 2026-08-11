#!/usr/bin/env python
"""Thin CLI: argparse -> viz.video.render_run / render_comparison
(ARCHITECTURE.md §5, §8). GPU-free — reads tracking-run artifacts only (§3).

    scripts/render_video.py --run runs/track/<run>/<seq> \\
        --source <video> --out runs/figures/<seq>_annotated.mp4

    scripts/render_video.py \\
        --run runs/track/<run_a>/<seq> --label bytetrack \\
        --run runs/track/<run_b>/<seq> --label botsort \\
        --source <video> --out runs/figures/<seq>_comparison.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from segtrack.utils.logging import get_logger
from segtrack.viz.video import render_comparison, render_run

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an annotated or side-by-side tracking video.")
    parser.add_argument(
        "--run", required=True, action="append", type=Path, help="runs/track/<run>/<sequence> (repeatable)"
    )
    parser.add_argument("--label", action="append", default=[], help="panel label per --run, for comparisons")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if len(args.run) == 1:
        out = render_run(args.run[0], args.source, args.out)
    else:
        labels = args.label or [r.parent.name for r in args.run]
        out = render_comparison(args.run, args.source, args.out, labels=labels)

    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
