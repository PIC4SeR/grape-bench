"""GRAPE-Track preparation on tiny synthetic sequences laid out like the release."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from segtrack.data import grape_track
from segtrack.data.cvat import parse_cvat_video
from segtrack.data.mot import read_mot

W, H = 64, 48
NAMES = {0: "grape"}


def _xml(n_frames: int | None, boxes: list[tuple[int, int, int]], meta: str = "job") -> str:
    """boxes: (track id, cvat frame, x offset)."""
    head = ""
    if meta == "job":
        head = f"<meta><job><size>{n_frames}</size></job></meta>"
    tracks: dict[int, list[str]] = {}
    for tid, frame, x in boxes:
        tracks.setdefault(tid, []).append(
            f'<box frame="{frame}" outside="0" occluded="0" keyframe="1" '
            f'xtl="{x}" ytl="10" xbr="{x + 10}" ybr="30" />'
        )
    body = "".join(f'<track id="{tid}" label="grape">{"".join(b)}</track>' for tid, b in tracks.items())
    return f'<?xml version="1.0"?><annotations><version>1.1</version>{head}{body}</annotations>'


def _make_sequence(root: Path, split: str, session: str, stamps: list[str], xml: str, ts_lines: list[str] | None):
    seq = root / split / session
    (seq / "frames").mkdir(parents=True)
    (seq / "labels").mkdir(parents=True)
    for stamp in stamps:
        cv2.imwrite(str(seq / "frames" / f"frame_{stamp}.jpg"), np.zeros((H, W, 3), np.uint8))
    (seq / "labels" / "annotations.xml").write_text(xml)
    if ts_lines is not None:
        (seq / "labels" / f"frame_timestamp_{session}.txt").write_text("\n".join(ts_lines) + "\n")
    return grape_track.sequence(root, split, session)


STAMPS = ["100.000001", "100.033334", "100.066667"]


def test_frames_follow_timestamp_file(tmp_path):
    seq = _make_sequence(
        tmp_path, "split10_1", "s1", STAMPS, _xml(3, [(0, 0, 5)]), [f"{s} {i}" for i, s in enumerate(STAMPS)]
    )
    fm = grape_track.resolve_frames(seq, parse_cvat_video(seq.annotations))
    assert [p.name for p in fm.frames] == [f"frame_{s}.jpg" for s in STAMPS]
    assert fm.source == "timestamps"
    assert (fm.width, fm.height) == (W, H)
    assert fm.notes == []


def test_mismatched_timestamp_file_falls_back_to_sorted_names(tmp_path):
    seq = _make_sequence(tmp_path, "split10_1", "s1", STAMPS, _xml(3, [(0, 0, 5)]), ["999.0 0", "999.1 1"])
    fm = grape_track.resolve_frames(seq, parse_cvat_video(seq.annotations))
    assert fm.source == "sorted names"
    assert [p.name for p in fm.frames] == sorted(f"frame_{s}.jpg" for s in STAMPS)
    assert any("does not list these frames" in n for n in fm.notes)


def test_ambiguous_frame_order_raises(tmp_path):
    seq = _make_sequence(tmp_path, "split10_1", "s1", STAMPS, _xml(5, [(0, 0, 5)]), None)
    with pytest.raises(grape_track.GrapeTrackError, match="cannot be recovered"):
        grape_track.resolve_frames(seq, parse_cvat_video(seq.annotations))


def test_drop_frames_of_other_sequence(tmp_path):
    foreign = ["200.000001", "200.033334"]
    _make_sequence(tmp_path, "split10_1", "s1", foreign, _xml(2, [(0, 0, 5)]), None)
    seq = _make_sequence(tmp_path, "split02_1", "s1", STAMPS + foreign, _xml(3, [(0, 0, 5)]), None)
    cvat = parse_cvat_video(seq.annotations)

    with pytest.raises(grape_track.GrapeTrackError):
        grape_track.resolve_frames(seq, cvat)
    fm = grape_track.resolve_frames(seq, cvat, {"drop_frames_of": "split10_1/s1"})
    assert [p.name for p in fm.frames] == [f"frame_{s}.jpg" for s in STAMPS]
    assert any("removed 2 frames" in n for n in fm.notes)


def test_boxes_past_last_image_are_dropped(tmp_path):
    xml = _xml(5, [(0, 0, 5), (0, 4, 5)])  # CVAT says 5 frames, only 3 images
    seq = _make_sequence(tmp_path, "split10_1", "s1", STAMPS, xml, [f"{s} {i}" for i, s in enumerate(STAMPS)])
    fm = grape_track.resolve_frames(seq, parse_cvat_video(seq.annotations))
    assert len(fm.frames) == 3
    assert fm.dropped_boxes == 1


def test_bare_export_without_meta(tmp_path):
    seq = _make_sequence(
        tmp_path, "split10_1", "s1", STAMPS, _xml(None, [(1, 2, 5)], meta=""), [f"{s} {i}" for i, s in enumerate(STAMPS)]
    )
    cvat = parse_cvat_video(seq.annotations)
    assert (cvat.width, cvat.height, cvat.n_frames) == (None, None, None)
    assert grape_track.resolve_frames(seq, cvat).source == "timestamps"


def test_build_detection_dataset_writes_yolo_labels(tmp_path):
    ts = [f"{s} {i}" for i, s in enumerate(STAMPS)]
    for split in ("split10_1", "split10_4", "split02_1"):
        _make_sequence(tmp_path / "raw", split, "s1", STAMPS, _xml(3, [(0, 1, 60)]), ts)  # box clipped at x=64
    splits = {"train": ["split10_1"], "val": ["split10_4"], "test": ["split02_1"]}

    data_yaml, records = grape_track.build_detection_dataset(tmp_path / "raw", tmp_path / "det", "s1", splits, NAMES)

    data = yaml.safe_load(data_yaml.read_text())
    assert data["train"] == "images/train" and data["names"] == {0: "grape"}
    labels = tmp_path / "det" / "labels" / "train" / "split10_1_s1"
    assert (labels / f"frame_{STAMPS[0]}.txt").read_text() == ""  # background frame
    cls, cx, cy, w, h = (labels / f"frame_{STAMPS[1]}.txt").read_text().split()
    assert cls == "0"
    assert float(cx) == pytest.approx(62 / W, abs=1e-5)  # clipped box: x in [60, 64]
    assert float(w) == pytest.approx(4 / W, abs=1e-5)
    assert (tmp_path / "det" / "images" / "test" / "split02_1_s1" / f"frame_{STAMPS[2]}.jpg").exists()
    assert [r["split"] for r in records] == ["train", "val", "test"]


def test_build_mot_sequence_renumbers_frames(tmp_path):
    ts = [f"{s} {i}" for i, s in enumerate(STAMPS)]
    _make_sequence(tmp_path / "raw", "split02_1", "s1", STAMPS, _xml(3, [(7, 0, 5), (7, 2, 8)]), ts)

    out, record = grape_track.build_mot_sequence(tmp_path / "raw", tmp_path / "mot", "split02_1", "s1", NAMES)

    assert sorted(p.name for p in (out / "img1").iterdir()) == ["000001.jpg", "000002.jpg", "000003.jpg"]
    gt = read_mot(out / "gt" / "gt.txt")
    assert gt["frame"].tolist() == [1, 3] and gt["id"].tolist() == [7, 7]
    seqinfo = (out / "seqinfo.ini").read_text()
    assert f"imWidth={W}" in seqinfo and "seqLength=3" in seqinfo
    assert record["boxes"] == 2
