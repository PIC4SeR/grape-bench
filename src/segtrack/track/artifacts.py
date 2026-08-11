"""The single reader/writer for tracking artifacts (ARCHITECTURE.md §4.2, §5).

Every downstream consumer goes through `load_tracks` / `load_masks`; nothing
else parses `tracks.parquet` / `masks.json` / `<sequence>.txt`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from segtrack.data.mot import write_mot

PARQUET_SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("track_id", pa.int32()),
        ("cls", pa.int16()),
        ("conf", pa.float32()),
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("w", pa.float32()),
        ("h", pa.float32()),
    ]
)


class TrackWriter:
    """Incremental writer for one `runs/track/<run>/<sequence>/` directory.

    Frames are flushed to disk as they arrive so a long video never sits
    fully in memory (ARCHITECTURE.md §5, `track/runner.py` contract). Use as
    a context manager so `close()` always runs.
    """

    def __init__(self, out_dir: Path, sequence_name: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sequence_name = sequence_name

        self._parquet_writer = pq.ParquetWriter(str(self.out_dir / "tracks.parquet"), PARQUET_SCHEMA)

        self._txt_file = open(self.out_dir / f"{sequence_name}.txt", "w")

        self._masks_file = open(self.out_dir / "masks.json", "w")
        self._masks_file.write("{")
        self._masks_first = True

    def write_frame(self, frame_idx: int, boxes, ids, clss, confs, masks) -> None:
        n = len(boxes)
        if n == 0:
            return
        boxes = np.asarray(boxes, dtype=np.float32).reshape(n, 4)
        ids = np.asarray(ids, dtype=np.int32).reshape(n)
        clss = np.asarray(clss, dtype=np.int16).reshape(n)
        confs = np.asarray(confs, dtype=np.float32).reshape(n)

        batch = pa.record_batch(
            [
                pa.array(np.full(n, frame_idx, dtype=np.int32)),
                pa.array(ids),
                pa.array(clss),
                pa.array(confs),
                pa.array(boxes[:, 0]),
                pa.array(boxes[:, 1]),
                pa.array(boxes[:, 2]),
                pa.array(boxes[:, 3]),
            ],
            schema=PARQUET_SCHEMA,
        )
        self._parquet_writer.write_batch(batch)

        for i in range(n):
            x, y, w, h = boxes[i].tolist()
            self._txt_file.write(f"{frame_idx},{int(ids[i])},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{confs[i]:.4f},-1,-1,-1\n")

        if masks:
            for i in range(n):
                mask = masks[i] if i < len(masks) else None
                if mask is None:
                    continue
                key = f"{frame_idx}:{int(ids[i])}"
                if not self._masks_first:
                    self._masks_file.write(",")
                self._masks_first = False
                self._masks_file.write(json.dumps(key) + ":" + json.dumps(mask))

    def close(self) -> None:
        self._parquet_writer.close()
        self._txt_file.close()
        self._masks_file.write("}")
        self._masks_file.close()

    def __enter__(self) -> "TrackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def write_frame(writer: TrackWriter, frame_idx: int, boxes, ids, clss, confs, masks) -> None:
    writer.write_frame(frame_idx, boxes, ids, clss, confs, masks)


def load_tracks(run_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / "tracks.parquet")


def load_masks(run_dir: Path) -> dict:
    with open(Path(run_dir) / "masks.json") as f:
        return json.load(f)


def to_mot(run_dir: Path) -> Path:
    """Path to `<sequence>.txt`, regenerating it from `tracks.parquet` if missing."""
    run_dir = Path(run_dir)
    candidates = sorted(run_dir.glob("*.txt"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(f"ambiguous MOT .txt files in {run_dir}: {candidates}")

    tracks = load_tracks(run_dir)
    mot_df = tracks[["frame", "track_id", "x", "y", "w", "h", "conf"]].copy()
    mot_df["_a"] = -1
    mot_df["_b"] = -1
    mot_df["_c"] = -1
    out_path = run_dir / f"{run_dir.name}.txt"
    write_mot(mot_df, out_path)
    return out_path
