"""Frame iteration and fps/size probing, shared by `track/` and `viz/`.

`source` may be a video file (anything OpenCV can decode) or a directory of
frame images (MOT-style `img1/000001.jpg`, ...), since both show up as
tracking inputs and GT sequences respectively (ARCHITECTURE.md §3, §4.3).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int


def _is_image_dir(source: Path) -> bool:
    return source.is_dir()


def _list_frame_files(source: Path) -> list[Path]:
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"no frame images ({IMAGE_EXTS}) found in {source}")
    return files


def probe_video(source: Path, fallback_fps: float = 30.0) -> VideoInfo:
    """Return width/height/fps/frame-count without decoding the whole source."""
    source = Path(source)
    if _is_image_dir(source):
        files = _list_frame_files(source)
        first = cv2.imread(str(files[0]))
        if first is None:
            raise OSError(f"could not read {files[0]}")
        h, w = first.shape[:2]
        return VideoInfo(width=w, height=h, fps=fallback_fps, n_frames=len(files))

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video source: {source}")
    try:
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)) or fallback_fps,
            n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(source: Path) -> Iterator[np.ndarray]:
    """Yield BGR frames in order, 0-indexed by iteration position.

    Callers apply the 1-based frame-index convention themselves (ARCHITECTURE.md §4.1).
    """
    source = Path(source)
    if _is_image_dir(source):
        for path in _list_frame_files(source):
            frame = cv2.imread(str(path))
            if frame is None:
                raise OSError(f"could not read {path}")
            yield frame
        return

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def open_writer(out_path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer for {out_path}")
    return writer
