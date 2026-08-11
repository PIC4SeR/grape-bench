"""Console + per-run file logging, shared by every script and library call."""

from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str, run_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Logger that always writes to the console, and to `<run_dir>/run.log` if given.

    Safe to call repeatedly with the same `name`: handlers are attached once.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)

    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "run.log"
        already_attached = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path for h in logger.handlers
        )
        if not already_attached:
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
            logger.addHandler(file_handler)

    return logger
