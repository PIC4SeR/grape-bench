"""Training wrapper around Ultralytics YOLO-seg (ARCHITECTURE.md §5).

`ultralytics` and `yaml` are imported lazily inside these functions so the
rest of the library — and `--help` on the CLI scripts — stays usable without
the full GPU stack installed.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from segtrack.config import dump_resolved
from segtrack.paths import RUNS_ROOT, resolve_data_path
from segtrack.utils.logging import get_logger
from segtrack.utils.seed import seed_everything

logger = get_logger(__name__)


def _resolve_path_entry(data_cfg: Path, data_yaml: dict) -> Path:
    root = resolve_data_path(data_yaml["path"])
    if not root.exists():
        raise FileNotFoundError(
            f"dataset path {root} (from `path:` in {data_cfg}) does not resolve. "
            f"Set PT_DATA_ROOT or update `path:` in {data_cfg}."
        )
    return root


def _resolve_dataset_root(data_cfg: Path, data_yaml: dict) -> Path:
    # data.yaml files without `path` list absolute split directories instead.
    if not data_yaml.get("path"):
        return data_cfg.parent
    return _resolve_path_entry(data_cfg, data_yaml)


DONE_MARKER = "DONE"


def train(cfg: dict, data_cfg: Path, project_dir: Path | None = None) -> Path:
    """Train a YOLO model per `cfg`. Returns the run directory.

    `cfg` must contain `model` (a weights name/path) and `name` (the run
    name); everything else is passed through to `YOLO(...).train(**cfg)`.
    Runs land in `project_dir/<name>` (default `RUNS_ROOT/train`). Fails fast
    if the dataset path in `data_cfg` does not resolve.

    Restartable: a finished run (marked by a `DONE` file) is not retrained,
    and an interrupted one resumes from `weights/last.pt`.
    """
    import yaml
    from ultralytics import YOLO

    data_cfg = Path(data_cfg)
    with open(data_cfg) as f:
        data_yaml = yaml.safe_load(f)
    dataset_root = _resolve_dataset_root(data_cfg, data_yaml)

    cfg = dict(cfg)
    seed = cfg.pop("seed", 0)
    seed_everything(seed)
    name = cfg.pop("name")
    model_name = cfg.pop("model")

    project_dir = Path(project_dir) if project_dir is not None else RUNS_ROOT / "train"
    run_dir = project_dir / name
    if (run_dir / DONE_MARKER).exists():
        logger.info("already trained: %s", run_dir)
        return run_dir
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        logger.info("resuming interrupted run %s", run_dir)
        YOLO(str(last)).train(resume=True)
        (run_dir / DONE_MARKER).touch()
        return run_dir

    # Dumped before training starts: project/name is deterministic (exist_ok=True
    # below), so the resolved config is on disk even if training later fails.
    dump_resolved(
        {"model": model_name, "name": name, "seed": seed, **cfg},
        run_dir,
        extra={"data_cfg": str(data_cfg), "dataset_root": str(dataset_root)},
    )

    resolved_data_yaml = {**data_yaml, "path": str(dataset_root)}
    with tempfile.TemporaryDirectory() as tmp:
        resolved_data_path = Path(tmp) / data_cfg.name
        with open(resolved_data_path, "w") as f:
            yaml.safe_dump(resolved_data_yaml, f)

        logger.info("training %s on %s -> %s", model_name, dataset_root, run_dir)
        model = YOLO(model_name)
        model.train(
            data=str(resolved_data_path),
            project=str(project_dir),
            name=name,
            seed=seed,
            exist_ok=True,
            **cfg,
        )

    (run_dir / DONE_MARKER).touch()
    return run_dir


def evaluate_split(weights: Path, data_cfg: Path, split: str = "test", **kw) -> dict[str, float]:
    """Score `weights` on one split of `data_cfg`; returns metrics as fractions.

    Keys: `box_precision`, `box_recall`, `box_map50`, `box_map75`, `box_map50_95`,
    plus the same with a `mask_` prefix for segmentation models. `kw` is
    forwarded to `YOLO.val` (e.g. `imgsz`, `batch`, `device`, `project`, `name`).
    """
    from ultralytics import YOLO

    results = YOLO(str(weights)).val(data=str(data_cfg), split=split, exist_ok=True, plots=False, **kw)
    metrics = {}
    groups = [("box", results.box)]
    if getattr(results, "seg", None) is not None:
        groups.append(("mask", results.seg))
    for prefix, m in groups:
        metrics.update(
            {
                f"{prefix}_precision": float(m.mp),
                f"{prefix}_recall": float(m.mr),
                f"{prefix}_map50": float(m.map50),
                f"{prefix}_map75": float(m.map75),
                f"{prefix}_map50_95": float(m.map),
            }
        )
    return metrics


def validate(weights: Path, data_cfg: Path, cfg: dict | None = None) -> Path:
    """Run Ultralytics validation for `weights` against `data_cfg`. Returns the run directory."""
    import yaml
    from ultralytics import YOLO

    data_cfg = Path(data_cfg)
    with open(data_cfg) as f:
        data_yaml = yaml.safe_load(f)
    dataset_root = _resolve_dataset_root(data_cfg, data_yaml)

    cfg = dict(cfg or {})
    name = cfg.pop("name", f"{Path(weights).stem}_val")
    project_dir = RUNS_ROOT / "train"

    resolved_data_yaml = {**data_yaml, "path": str(dataset_root)}
    with tempfile.TemporaryDirectory() as tmp:
        resolved_data_path = Path(tmp) / data_cfg.name
        with open(resolved_data_path, "w") as f:
            yaml.safe_dump(resolved_data_yaml, f)

        logger.info("validating %s on %s", weights, dataset_root)
        model = YOLO(str(weights))
        results = model.val(
            data=str(resolved_data_path),
            project=str(project_dir),
            name=name,
            exist_ok=True,
            **cfg,
        )

    run_dir = Path(results.save_dir)
    dump_resolved(
        {"weights": str(weights), "name": name, **cfg},
        run_dir,
        extra={"data_cfg": str(data_cfg), "dataset_root": str(dataset_root)},
    )
    return run_dir
