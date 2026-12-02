"""CVAT-for-video XML → canonical GT (ARCHITECTURE.md §4.3, §5).

Polygons are converted to RLE via `data/mot.py` so GT and predictions share
one code path and cannot drift.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from segtrack.data.mot import polygons_to_rle, write_mot

OCCLUDED_VISIBILITY = 0.5
VISIBLE_VISIBILITY = 1.0


@dataclass
class CvatAnnotation:
    frame: int  # 1-based
    track_id: int
    label: str
    box: tuple[float, float, float, float] | None  # x, y, w, h (pixels)
    polygon: list[tuple[float, float]] | None
    occluded: bool


@dataclass
class CvatSequence:
    # None when the export does not carry them: CVAT *job* exports have no
    # <original_size>, and bare exports have no <meta> at all. Callers then
    # take them from the frames themselves.
    width: int | None
    height: int | None
    n_frames: int | None
    annotations: list[CvatAnnotation] = field(default_factory=list)


def _bool_attr(elem: ET.Element, name: str) -> bool:
    return elem.get(name, "0") == "1"


def _parse_points(points: str) -> list[tuple[float, float]]:
    pts = []
    for pair in points.strip().split(";"):
        x_str, y_str = pair.split(",")
        pts.append((float(x_str), float(y_str)))
    return pts


def _optional_int(text: str | None) -> int | None:
    return int(float(text)) if text not in (None, "") else None


def parse_cvat_video(xml_path: Path) -> CvatSequence:
    """Parse a CVAT-for-video (XML 1.1) export into per-frame annotations, 1-based.

    Accepts task exports (`<meta><task>`), job exports (`<meta><job>`, no
    `<original_size>`) and bare exports with no `<meta>`; whatever the export
    does not state comes back as None.
    """
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    if root.tag != "annotations":
        raise ValueError(f"{xml_path}: root element is <{root.tag}>, expected <annotations>")

    meta = root.find("meta/task")
    if meta is None:
        meta = root.find("meta/job")
    width = height = n_frames = None
    if meta is not None:
        n_frames = _optional_int(meta.findtext("size"))
        size_elem = meta.find("original_size")
        if size_elem is not None:
            width = _optional_int(size_elem.findtext("width"))
            height = _optional_int(size_elem.findtext("height"))

    annotations: list[CvatAnnotation] = []
    for track in root.findall("track"):
        track_id = int(track.get("id"))
        label = track.get("label")

        shapes = sorted(
            list(track.findall("box")) + list(track.findall("polygon")),
            key=lambda e: int(e.get("frame")),
        )
        for shape in shapes:
            if _bool_attr(shape, "outside"):
                # Track absent on this frame: emit no row, break the segment.
                continue
            frame_1based = int(shape.get("frame")) + 1
            occluded = _bool_attr(shape, "occluded")

            if shape.tag == "box":
                xtl, ytl = float(shape.get("xtl")), float(shape.get("ytl"))
                xbr, ybr = float(shape.get("xbr")), float(shape.get("ybr"))
                box = (xtl, ytl, xbr - xtl, ybr - ytl)
                polygon = None
            else:
                polygon = _parse_points(shape.get("points"))
                box = None

            annotations.append(
                CvatAnnotation(
                    frame=frame_1based,
                    track_id=track_id,
                    label=label,
                    box=box,
                    polygon=polygon,
                    occluded=occluded,
                )
            )

    return CvatSequence(width=width, height=height, n_frames=n_frames, annotations=annotations)


def _polygon_bbox(polygon: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return x0, y0, x1 - x0, y1 - y0


def _write_seqinfo(path: Path, name: str, width: int, height: int, n_frames: int, fps: float) -> None:
    path.write_text(
        "[Sequence]\n"
        f"name={name}\n"
        "imDir=img1\n"
        f"frameRate={fps:g}\n"
        f"seqLength={n_frames}\n"
        f"imWidth={width}\n"
        f"imHeight={height}\n"
        "imExt=.jpg\n"
    )


def cvat_to_mot(
    xml_path: Path,
    out_dir: Path,
    class_map: dict[str, int],
    fps: float = 30.0,
    width: int | None = None,
    height: int | None = None,
    n_frames: int | None = None,
) -> Path:
    """Convert a CVAT-for-video XML into the §4.3 GT layout under `out_dir`.

    `out_dir` should be `paths.run_dir("gt", sequence_name)`. Returns `out_dir`.
    `width`/`height`/`n_frames` override (or fill in) what the export states;
    pass them from the actual frames. With `n_frames` given, annotations on
    frames past the end of the sequence are dropped.
    """
    seq = parse_cvat_video(xml_path)
    width = width or seq.width
    height = height or seq.height
    n_frames = n_frames or seq.n_frames
    if width is None or height is None or n_frames is None:
        raise ValueError(f"{xml_path}: frame size/count not in the export; pass width, height and n_frames")

    out_dir = Path(out_dir)
    gt_dir = out_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    masks: dict[str, dict] = {}
    for ann in seq.annotations:
        if ann.frame > n_frames:
            continue
        if ann.label not in class_map:
            raise KeyError(f"label {ann.label!r} not in class_map {sorted(class_map)}")
        cls = class_map[ann.label]
        vis = OCCLUDED_VISIBILITY if ann.occluded else VISIBLE_VISIBILITY

        if ann.polygon is not None:
            x, y, w, h = _polygon_bbox(ann.polygon)
            flat = [coord for pt in ann.polygon for coord in pt]
            rle = polygons_to_rle([flat], height, width)
            masks[f"{ann.frame}:{ann.track_id}"] = rle
        else:
            x, y, w, h = ann.box

        rows.append([ann.frame, ann.track_id, x, y, w, h, 1, cls, vis])

    df = pd.DataFrame(rows, columns=["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"])
    df = df.sort_values(["frame", "id"]).reset_index(drop=True)
    write_mot(df, gt_dir / "gt.txt")

    with open(gt_dir / "masks.json", "w") as f:
        json.dump(masks, f)

    _write_seqinfo(out_dir / "seqinfo.ini", name=out_dir.name, width=width, height=height, n_frames=n_frames, fps=fps)

    return out_dir
