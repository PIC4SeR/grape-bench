"""The only module allowed to know absolute paths (ARCHITECTURE.md §2, §5).

Every other module receives paths as arguments or reaches them through
`run_dir`; nothing else in segtrack reads PT_DATA_ROOT / PT_RUNS_ROOT or
hardcodes a filesystem location.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# ~95% full and shared; artifacts default off of it onto the faster, roomier
# workspace nvme instead (see ARCHITECTURE.md §5, §9).
DATA_ROOT: Path = Path(os.environ.get("PT_DATA_ROOT", "/media/data/giorgio-audrito"))

RUNS_ROOT: Path = Path(os.environ.get("PT_RUNS_ROOT", str(REPO_ROOT / "runs")))

_RUN_KINDS = ("train", "track", "eval", "gt", "figures")


def run_dir(kind: str, name: str, create: bool = True) -> Path:
    """Return `RUNS_ROOT/<kind>/<name>`, optionally creating it.

    `kind` must be one of: train, track, eval, gt, figures.
    """
    if kind not in _RUN_KINDS:
        raise ValueError(f"unknown run kind {kind!r}, expected one of {_RUN_KINDS}")
    path = RUNS_ROOT / kind / name
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_data_path(path: str | Path) -> Path:
    """Resolve a dataset-relative path against DATA_ROOT.

    Absolute paths pass through unchanged; this is how `configs/data/*.yaml`
    stays free of machine-specific absolute paths while still being usable.
    """
    path = Path(path)
    return path if path.is_absolute() else DATA_ROOT / path
