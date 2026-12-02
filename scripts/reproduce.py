#!/usr/bin/env python
"""Reproduce Tables 5-7 of the GRAPE data descriptor. See docs/REPRODUCING.md.

    python scripts/reproduce.py fetch                 # download GRAPE-Track + GRAPE-Seg from Zenodo
    python scripts/reproduce.py fetch --track-from DIR --seg-from DIR   # ...or import local copies
    python scripts/reproduce.py prepare               # build detection / tracking / segmentation inputs
    python scripts/reproduce.py table5                # detection   (trains 6 YOLOv8n models)
    python scripts/reproduce.py table6                # tracking    (uses the Table 5 models)
    python scripts/reproduce.py table7                # segmentation (trains 7 YOLOv8n-seg models)
    python scripts/reproduce.py report                # runs/paper/report.md: reproduced vs paper
    python scripts/reproduce.py all                   # prepare + all tables + report

Every step resumes where it stopped. `--smoke` runs the same steps on CPU with
one epoch on a few images, to check the setup in minutes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from segtrack.paper import pipeline
from segtrack.paper.report import write_report
from segtrack.paths import DATA_ROOT, REPO_ROOT
from segtrack.utils.logging import get_logger

logger = get_logger("reproduce")

TABLE_STEPS = {"5": pipeline.table5, "6": pipeline.table6, "7": pipeline.table7}


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT, help="datasets folder (default: $PT_DATA_ROOT or <repo>/data)")
    parser.add_argument("--out", type=Path, default=None, help="results folder (default: runs/paper, or runs/smoke)")
    parser.add_argument("--sessions", nargs="+", default=None, help="subset of sessions, e.g. 2025_06_27")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, few images, CPU: checks the pipeline only")
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu (default: auto)")
    parser.add_argument("--force", action="store_true", help="recompute metrics and tracking (not training)")


def _fetch(args, protocol: dict) -> None:
    from segtrack.data.fetch import fetch

    targets = {"track": ("GRAPE-Track", "grape_track"), "seg": ("GRAPE-Seg", "grape_seg")}
    for key in args.datasets:
        folder, zenodo_key = targets[key]
        dest = args.data_dir / folder
        source = getattr(args, f"{key}_from")
        logger.info("fetching %s into %s", folder, dest)
        fetch(dest, record=protocol["zenodo"][zenodo_key], source=source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

    p = sub.add_parser("fetch", help="get the datasets (Zenodo, or a local copy)")
    p.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    p.add_argument("--datasets", nargs="+", choices=["track", "seg"], default=["track", "seg"])
    p.add_argument("--track-from", type=Path, default=None, help="local GRAPE-Track archives or folder")
    p.add_argument("--seg-from", type=Path, default=None, help="local GRAPE-Seg archives or folder")

    for name, help_text in [
        ("prepare", "build the inputs of every experiment"),
        ("table5", "detection, per session"),
        ("table6", "tracking, per session"),
        ("table7", "segmentation, per session and pooled"),
        ("report", "compare reproduced and reported numbers"),
    ]:
        _common(sub.add_parser(name, help=help_text))
    p = sub.add_parser("all", help="prepare, Tables 5-7, report")
    _common(p)
    p.add_argument("--tables", nargs="+", choices=list(TABLE_STEPS), default=list(TABLE_STEPS))

    args = parser.parse_args()
    protocol = pipeline.load_protocol()

    if args.step == "fetch":
        _fetch(args, protocol)
        return

    out = args.out or REPO_ROOT / "runs" / ("smoke" if args.smoke else "paper")
    out.mkdir(parents=True, exist_ok=True)
    ws = pipeline.Workspace(data_dir=args.data_dir.resolve(), out_dir=out.resolve())
    sessions = args.sessions or (protocol["sessions"][:1] if args.smoke else protocol["sessions"])
    unknown = sorted(set(sessions) - set(protocol["sessions"]))
    if unknown:
        parser.error(f"unknown sessions {unknown}; choose from {protocol['sessions']}")
    settings = pipeline.Settings(sessions=sessions, smoke=args.smoke, device=args.device, force=args.force)
    # Keep Ultralytics' own downloads (e.g. the AMP check model) out of the repo root.
    os.chdir(ws.out_dir)

    try:
        if args.step in ("prepare", "all"):
            pipeline.prepare(ws, protocol, sessions)
        if args.step == "all":
            steps = args.tables
        elif args.step.startswith("table"):
            steps = [args.step.removeprefix("table")]
        else:
            steps = []
        if steps:
            pipeline.preflight(ws, protocol, settings, steps)
        for table in steps:
            df = TABLE_STEPS[table](ws, protocol, settings)
            logger.info("Table %s:\n%s", table, df.to_string(index=False))
        if args.step in ("report", "all"):
            report = write_report(ws.out_dir, smoke=args.smoke)
            print(report.read_text())
            logger.info("report written to %s", report)
    except pipeline.StepError as err:
        logger.error("%s", err)
        sys.exit(1)


if __name__ == "__main__":
    main()
