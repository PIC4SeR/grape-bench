"""YAML load / override / dump — the reproducibility backbone (ARCHITECTURE.md §6).

Every script: `load_config` a recipe, apply `--set` overrides, do the work,
then `dump_resolved` before or after so the run directory always carries the
fully merged config plus the git SHA it ran at.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import yaml

from segtrack.paths import REPO_ROOT


def load_config(path: Path | None, overrides: list[str] | None = None) -> dict:
    """Load a YAML config and apply `key.sub=value` overrides on top.

    Override values are YAML-parsed, so `epochs=200` gives an int, `imgsz=[640,640]`
    a list, and `name=foo` a plain string. `path=None` starts from an empty
    config, for CLIs where the recipe file is optional and overrides alone
    are enough.
    """
    if path is None:
        cfg: dict = {}
    else:
        path = Path(path)
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"{path}: top-level YAML must be a mapping, got {type(cfg).__name__}")

    for override in overrides or []:
        key, sep, raw_value = override.partition("=")
        if not sep:
            raise ValueError(f"override {override!r} must be in 'key=value' form")
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw_value))
    return cfg


def _set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def git_sha(short: bool = True) -> str:
    """Current HEAD SHA, or 'unknown' outside a git checkout."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return bool(out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def dump_resolved(cfg: dict, out_dir: Path, extra: dict | None = None) -> Path:
    """Write `resolved_config.yaml`: the merged config + git_sha + dirty flag.

    If it is not in the run dir, the run did not happen (ARCHITECTURE.md §6).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = dict(cfg)
    resolved["git_sha"] = git_sha()
    resolved["git_dirty"] = _git_dirty()
    if extra:
        resolved.update(extra)

    out_path = out_dir / "resolved_config.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    return out_path
