"""Artifact-driven overlay rendering — GPU-free (ARCHITECTURE.md §3, §5).

Reads `track/artifacts.py` output only; a re-render with a new overlay style
costs seconds and never touches a model.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from segtrack.track.artifacts import load_masks, load_tracks
from segtrack.utils.video_io import iter_frames, open_writer, probe_video
from segtrack.viz.overlay import draw_masks

TRAIL_LENGTH = 15
_LABEL_BAR_H = 28


def _centroid(x: float, y: float, w: float, h: float) -> tuple[float, float]:
    return x + w / 2, y + h / 2


def _frame_detections(tracks_df, masks: dict, frame_idx: int):
    rows = tracks_df[tracks_df["frame"] == frame_idx]
    ids = rows["track_id"].to_numpy()
    clss = rows["cls"].to_numpy()
    confs = rows["conf"].to_numpy()
    boxes = rows[["x", "y", "w", "h"]].to_numpy()
    frame_masks = [masks.get(f"{frame_idx}:{int(tid)}") for tid in ids]
    return boxes, ids, clss, confs, frame_masks


def _update_trails(trails: dict, ids, boxes) -> dict[int, list]:
    for tid, box in zip(ids, boxes):
        if tid < 0:
            continue
        trails[int(tid)].append(_centroid(*box))
    return {tid: list(pts) for tid, pts in trails.items()}


def render_run(run_dir: Path, source: Path, out_mp4: Path, **style) -> Path:
    """Render one tracking run's masks/ids over `source` into `out_mp4`."""
    run_dir = Path(run_dir)
    tracks = load_tracks(run_dir)
    masks = load_masks(run_dir)
    info = probe_video(source)

    show_trails = style.pop("trails", True)
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))

    writer = open_writer(out_mp4, info.width, info.height, info.fps)
    try:
        for frame_idx, frame in enumerate(iter_frames(source), start=1):
            boxes, ids, clss, confs, frame_masks = _frame_detections(tracks, masks, frame_idx)
            trail_arg = _update_trails(trails, ids, boxes) if show_trails else None
            overlay = draw_masks(frame, frame_masks, ids, clss, confs, trails=trail_arg, **style)
            writer.write(overlay)
    finally:
        writer.release()

    return Path(out_mp4)


def render_comparison(run_dirs: list[Path], source: Path, out_mp4: Path, labels: list[str]) -> Path:
    """Side-by-side overlay video comparing multiple tracking runs of the same sequence."""
    if len(run_dirs) != len(labels):
        raise ValueError("run_dirs and labels must be the same length")

    runs = [(load_tracks(Path(d)), load_masks(Path(d))) for d in run_dirs]
    info = probe_video(source)
    trails_per_run = [defaultdict(lambda: deque(maxlen=TRAIL_LENGTH)) for _ in run_dirs]

    out_w, out_h = info.width * len(run_dirs), info.height + _LABEL_BAR_H
    writer = open_writer(out_mp4, out_w, out_h, info.fps)
    try:
        for frame_idx, frame in enumerate(iter_frames(source), start=1):
            panels = []
            for (tracks, masks), trails, label in zip(runs, trails_per_run, labels):
                boxes, ids, clss, confs, frame_masks = _frame_detections(tracks, masks, frame_idx)
                trail_arg = _update_trails(trails, ids, boxes)
                overlay = draw_masks(frame, frame_masks, ids, clss, confs, trails=trail_arg)

                bar = np.full((_LABEL_BAR_H, info.width, 3), 32, dtype=np.uint8)
                cv2.putText(bar, label, (8, _LABEL_BAR_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(np.vstack([bar, overlay]))

            writer.write(np.hstack(panels))
    finally:
        writer.release()

    return Path(out_mp4)
