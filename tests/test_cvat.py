from pathlib import Path

import pytest

from segtrack.data.cvat import cvat_to_mot, parse_cvat_video
from segtrack.data.mot import read_mot

FIXTURE = Path(__file__).parent / "fixtures" / "cvat" / "sample.xml"
CLASS_MAP = {"grape_bunch": 0, "leaf": 1}


def test_parse_cvat_video_size_and_rebasing():
    seq = parse_cvat_video(FIXTURE)

    assert (seq.width, seq.height, seq.n_frames) == (100, 80, 3)
    # CVAT frame=0 (box, track 0) rebases to the MOTChallenge 1-based frame=1.
    assert any(a.frame == 1 and a.track_id == 0 for a in seq.annotations)


def test_parse_cvat_video_outside_emits_no_row():
    seq = parse_cvat_video(FIXTURE)
    track0 = [a for a in seq.annotations if a.track_id == 0]
    # CVAT frame=2 has outside="1": no annotation should be emitted for it.
    assert all(a.frame != 3 for a in track0)
    assert len(track0) == 2


def test_parse_cvat_video_occluded_flag():
    seq = parse_cvat_video(FIXTURE)
    by_frame = {a.frame: a for a in seq.annotations if a.track_id == 0}

    assert by_frame[1].occluded is False
    assert by_frame[2].occluded is True


def test_parse_cvat_video_polygon_track():
    seq = parse_cvat_video(FIXTURE)
    leaf = next(a for a in seq.annotations if a.track_id == 1)

    assert leaf.label == "leaf"
    assert leaf.polygon == [(40.0, 40.0), (60.0, 40.0), (60.0, 60.0), (40.0, 60.0)]
    assert leaf.box is None


def test_cvat_to_mot_writes_gt_layout(tmp_path):
    out_dir = cvat_to_mot(FIXTURE, tmp_path / "seqA", CLASS_MAP)

    assert (out_dir / "gt" / "gt.txt").exists()
    assert (out_dir / "gt" / "masks.json").exists()
    assert (out_dir / "seqinfo.ini").exists()

    seqinfo = (out_dir / "seqinfo.ini").read_text()
    assert "imWidth=100" in seqinfo
    assert "imHeight=80" in seqinfo
    assert "seqLength=3" in seqinfo


def test_cvat_to_mot_occluded_reduces_visibility(tmp_path):
    out_dir = cvat_to_mot(FIXTURE, tmp_path / "seqA", CLASS_MAP)
    gt = read_mot(out_dir / "gt" / "gt.txt")

    visible = gt[(gt["frame"] == 1) & (gt["id"] == 0)].iloc[0]
    occluded = gt[(gt["frame"] == 2) & (gt["id"] == 0)].iloc[0]

    assert visible["vis"] == pytest.approx(1.0)
    assert occluded["vis"] == pytest.approx(0.5)


def test_cvat_to_mot_unknown_label_raises(tmp_path):
    with pytest.raises(KeyError):
        cvat_to_mot(FIXTURE, tmp_path / "seqB", {"grape_bunch": 0})  # missing "leaf"
