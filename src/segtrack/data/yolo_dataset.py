"""Read a YOLO-seg dataset for *inspection* — Ultralytics handles it for
training. Feeds notebook `00`: image/label enumeration, polygon parsing,
per-class instance counts, mask-area statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from segtrack.paths import resolve_data_path

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class Instance:
    cls: int
    polygon: np.ndarray  # (N, 2), normalized [0, 1]


@dataclass
class DatasetStats:
    n_images: int
    n_labeled_images: int
    class_names: dict[int, str]
    instance_counts: dict[int, int]
    area_fraction: dict[int, list[float]]  # per-class polygon area as a fraction of image area


def load_data_yaml(path: Path) -> dict:
    """Load an Ultralytics data.yaml and resolve `path` against PT_DATA_ROOT."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = resolve_data_path(cfg["path"])
    if not root.exists():
        raise FileNotFoundError(
            f"{path}: dataset root {root} does not exist. "
            f"Set PT_DATA_ROOT or update `path:` in {path}."
        )
    cfg["_root"] = root
    return cfg


def _labels_dir_for(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    raise ValueError(f"cannot infer labels dir: no 'images' path component in {images_dir}")


def list_images(data_cfg: dict, split: str) -> list[Path]:
    images_dir = data_cfg["_root"] / data_cfg[split]
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_path_for(images_dir: Path, img_path: Path) -> Path:
    """Map an image path to its YOLO-seg label path (`images/` -> `labels/`, `.txt`)."""
    return (_labels_dir_for(images_dir) / img_path.relative_to(images_dir)).with_suffix(".txt")


def parse_label_file(path: Path) -> list[Instance]:
    """Parse a YOLO-seg label file: one `cls x1 y1 x2 y2 ...` polygon per line."""
    if not path.exists():
        return []
    instances = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        cls = int(float(parts[0]))
        coords = np.array(parts[1:], dtype=np.float64).reshape(-1, 2)
        instances.append(Instance(cls=cls, polygon=coords))
    return instances


def polygon_area_fraction(polygon: np.ndarray) -> float:
    """Shoelace-formula area of a normalized polygon == fraction of image area."""
    x, y = polygon[:, 0], polygon[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_stats(data_cfg: dict, split: str = "train") -> DatasetStats:
    images_dir = data_cfg["_root"] / data_cfg[split]
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)

    names = data_cfg.get("names", {})
    class_names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))

    instance_counts: dict[int, int] = {}
    area_fraction: dict[int, list[float]] = {}
    n_labeled = 0

    for img in images:
        instances = parse_label_file(label_path_for(images_dir, img))
        if instances:
            n_labeled += 1
        for inst in instances:
            instance_counts[inst.cls] = instance_counts.get(inst.cls, 0) + 1
            area_fraction.setdefault(inst.cls, []).append(polygon_area_fraction(inst.polygon))

    return DatasetStats(
        n_images=len(images),
        n_labeled_images=n_labeled,
        class_names=class_names,
        instance_counts=instance_counts,
        area_fraction=area_fraction,
    )
