"""MOTChallenge CSV I/O and RLE mask helpers.

The single code path GT (`data/cvat.py`) and tracking output
(`track/artifacts.py`) both funnel through, so the two artifact families
cannot drift apart (ARCHITECTURE.md §4.1, §5).

MOTChallenge uses two different field counts by convention, and both are
valid input here:
  - results/tracks (10 fields): frame,id,x,y,w,h,conf,-1,-1,-1
  - ground truth   (9 fields):  frame,id,x,y,w,h,conf,cls,vis
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

TRACK_COLUMNS = ["frame", "track_id", "x", "y", "w", "h", "conf", "_a", "_b", "_c"]
GT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]


def write_mot(df: pd.DataFrame, path: Path) -> None:
    """Write a MOT CSV: no header, columns in `df`'s existing order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, header=False, index=False)


def read_mot(path: Path) -> pd.DataFrame:
    """Read a MOT CSV, inferring track-result (10-col) vs GT (9-col) naming by width."""
    path = Path(path)
    if path.stat().st_size == 0:
        # A tracker that confirmed no track writes an empty file.
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in TRACK_COLUMNS})
        return empty.astype({"frame": "int32", "track_id": "int32"})
    raw = pd.read_csv(path, header=None)
    n = raw.shape[1]
    if n == len(TRACK_COLUMNS):
        raw.columns = TRACK_COLUMNS
    elif n == len(GT_COLUMNS):
        raw.columns = GT_COLUMNS
    else:
        raw.columns = [f"col{i}" for i in range(n)]
    id_col = "track_id" if "track_id" in raw.columns else "id"
    raw["frame"] = raw["frame"].astype("int32")
    raw[id_col] = raw[id_col].astype("int32")
    for c in ("x", "y", "w", "h"):
        raw[c] = raw[c].astype("float32")
    return raw


def polygons_to_rle(polys: list, h: int, w: int) -> dict:
    """Merge one or more polygons (each a flat [x1,y1,x2,y2,...] sequence, pixel coords)
    belonging to a single instance into one COCO RLE mask.
    """
    if not polys:
        raise ValueError("polygons_to_rle requires at least one polygon")
    flat = [np.asarray(p, dtype=np.float64).reshape(-1).tolist() for p in polys]
    rles = mask_utils.frPyObjects(flat, h, w)
    merged = mask_utils.merge(rles)
    counts = merged["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(merged["size"][0]), int(merged["size"][1])], "counts": counts}


def rle_to_mask(rle: dict) -> np.ndarray:
    """Decode a COCO RLE dict (ASCII `counts`) into a boolean (h, w) mask."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    return mask_utils.decode({"size": rle["size"], "counts": counts}).astype(bool)


def mask_iou(a, b) -> float:
    """IoU between two masks, each either a COCO RLE dict or a boolean ndarray."""
    am = rle_to_mask(a) if isinstance(a, dict) else np.asarray(a, dtype=bool)
    bm = rle_to_mask(b) if isinstance(b, dict) else np.asarray(b, dtype=bool)
    inter = int(np.logical_and(am, bm).sum())
    union = int(np.logical_or(am, bm).sum())
    return float(inter) / float(union) if union > 0 else 0.0
