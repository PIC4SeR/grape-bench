"""Pure-function frame overlay: alpha-blended masks, contours, label chips, trails.

No file I/O, no model — `viz/video.py` is the only caller that touches disk
(ARCHITECTURE.md §5).
"""

from __future__ import annotations

import cv2
import numpy as np

from segtrack.data.mot import rle_to_mask
from segtrack.viz.style import color_for_track_id

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.45
_FONT_THICKNESS = 1


def _as_mask(mask) -> np.ndarray | None:
    if mask is None:
        return None
    return rle_to_mask(mask) if isinstance(mask, dict) else np.asarray(mask, dtype=bool)


def _color_bgr(tid: int) -> tuple[int, int, int]:
    r, g, b = color_for_track_id(tid)
    return int(b * 255), int(g * 255), int(r * 255)


def _draw_label_chip(img: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
    (tw, th), baseline = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)
    pad = 4
    x0, y0 = max(0, x), max(0, y - th - baseline - 2 * pad)
    x1, y1 = x0 + tw + 2 * pad, y0 + th + baseline + 2 * pad
    chip = img[y0:y1, x0:x1]
    fill = np.full_like(chip, color)
    cv2.addWeighted(fill, 0.85, chip, 0.15, 0, dst=chip)
    text_color = (255, 255, 255) if sum(color) < 400 else (20, 20, 20)
    cv2.putText(img, text, (x0 + pad, y1 - pad - baseline // 2), _FONT, _FONT_SCALE, text_color, _FONT_THICKNESS, cv2.LINE_AA)


def draw_masks(
    img: np.ndarray,
    masks,
    ids,
    clss,
    confs,
    alpha: float = 0.45,
    contours: bool = True,
    labels: bool = True,
    trails: dict | None = None,
) -> np.ndarray:
    """Draw alpha-filled masks + crisp contours + label chips onto a copy of `img` (BGR).

    `masks[i]` is a COCO RLE dict or boolean `(h, w)` array, aligned with
    `ids`/`clss`/`confs`; a `None` entry is skipped. `clss[i]` is rendered
    with `str()`, so callers may pass either raw class ids or already
    name-resolved strings — this function never touches a `data` config.
    `trails`, if given, maps `int(id) -> [(x, y), ...]` centroid history
    (oldest first) for a fading motion trail.
    """
    n = len(ids)
    mask_arrays = [_as_mask(masks[i]) if masks is not None else None for i in range(n)]

    fill_layer = img.copy()
    for i in range(n):
        mask = mask_arrays[i]
        if mask is not None:
            fill_layer[mask] = _color_bgr(int(ids[i]))
    out = cv2.addWeighted(fill_layer, alpha, img, 1 - alpha, 0)

    for i in range(n):
        mask = mask_arrays[i]
        if mask is None:
            continue
        tid = int(ids[i])
        color = _color_bgr(tid)

        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        x0, y0 = int(xs.min()), int(ys.min())

        if contours:
            found, _ = cv2.findContours((mask.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, found, -1, color, thickness=2, lineType=cv2.LINE_AA)

        if trails and tid in trails:
            pts = trails[tid]
            for j in range(1, len(pts)):
                fade = j / len(pts)
                trail_color = tuple(int(c * fade) for c in color)
                cv2.line(out, tuple(map(int, pts[j - 1])), tuple(map(int, pts[j])), trail_color, thickness=2, lineType=cv2.LINE_AA)

        if labels:
            
            if confs is False:
                text = f"{tid} | {clss[i]}"
            else:
                conf = confs[i] if confs is not None else float("nan")
                text = f"{tid} | {clss[i]} | {conf:.2f}"
            _draw_label_chip(out, x0, y0, text, color)

    return out
