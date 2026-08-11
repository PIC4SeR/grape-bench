"""Streams Ultralytics tracking inference into the §4.2 artifact schema.

Ultralytics `Results` objects do not leak past this module — everything is
converted to plain arrays at the boundary before `TrackWriter` sees it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from segtrack.track.artifacts import TrackWriter
from segtrack.utils.logging import get_logger
from segtrack.utils.video_io import probe_video

logger = get_logger(__name__)

_LOG_EVERY = 200


def _mask_to_rle(mask_bool: np.ndarray) -> dict:
    from pycocotools import mask as mask_utils

    rle = mask_utils.encode(np.asfortranarray(mask_bool.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": counts}


def _xywh_topleft(boxes_xywh_center: np.ndarray) -> np.ndarray:
    x = boxes_xywh_center[:, 0] - boxes_xywh_center[:, 2] / 2
    y = boxes_xywh_center[:, 1] - boxes_xywh_center[:, 3] / 2
    return np.stack([x, y, boxes_xywh_center[:, 2], boxes_xywh_center[:, 3]], axis=1)


def run_tracking(weights: Path, source: Path, tracker_cfg: Path, out_dir: Path, **kw) -> Path:
    """Run `weights` + `tracker_cfg` over `source`, writing artifacts into `out_dir`.

    `out_dir` should already be `paths.run_dir("track", f"{run_name}/{sequence}")`.
    `kw['sequence_name']` names the `<sequence>.txt` file; defaults to `source`'s stem.
    Everything else in `kw` is forwarded to `model.track(...)`.
    """
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    kw = dict(kw)
    sequence_name = kw.pop("sequence_name", None) or Path(source).stem

    info = probe_video(source)
    logger.info("tracking %s (%d frames) with %s -> %s", source, info.n_frames, tracker_cfg, out_dir)

    model = YOLO(str(weights))
    stream = model.track(
        source=str(source),
        tracker=str(tracker_cfg),
        stream=True,
        persist=True,
        verbose=False,
        **kw,
    )

    with TrackWriter(out_dir, sequence_name) as writer:
        for frame_idx, result in enumerate(stream, start=1):
            boxes_obj = result.boxes
            if boxes_obj is None or len(boxes_obj) == 0:
                continue

            boxes = _xywh_topleft(boxes_obj.xywh.cpu().numpy())
            ids = (
                boxes_obj.id.cpu().numpy().astype(int)
                if boxes_obj.id is not None
                else np.full(len(boxes_obj), -1, dtype=int)
            )
            clss = boxes_obj.cls.cpu().numpy().astype(int)
            confs = boxes_obj.conf.cpu().numpy()

            masks = None
            if result.masks is not None:
                masks_data = result.masks.data.cpu().numpy().astype(bool)
                masks = [_mask_to_rle(masks_data[i]) for i in range(masks_data.shape[0])]

            writer.write_frame(frame_idx, boxes, ids, clss, confs, masks)

            if frame_idx % _LOG_EVERY == 0:
                logger.info("frame %d/%s", frame_idx, info.n_frames or "?")

    logger.info("done: %s", out_dir)
    return out_dir
