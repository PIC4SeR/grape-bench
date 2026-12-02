"""Scoring, report and data-fetch pieces of the paper reproduction."""

import zipfile

import pandas as pd
import pytest

from segtrack.data import grape_seg
from segtrack.data.fetch import extract
from segtrack.data.mot import read_mot, write_mot
from segtrack.eval.trackeval_adapter import evaluate
from segtrack.paper import pipeline
from segtrack.paper.report import compare
from segtrack.track.artifacts import TrackWriter


def _gt_sequence(root, name="seqA"):
    """3 frames, two objects moving right; MOT GT layout."""
    rows = []
    for frame in (1, 2, 3):
        rows.append([frame, 1, 10 + 5 * frame, 10, 20, 20, 1, 1, 1.0])
        rows.append([frame, 2, 60 + 5 * frame, 10, 20, 20, 1, 1, 1.0])
    seq = root / name
    write_mot(pd.DataFrame(rows), seq / "gt" / "gt.txt")
    (seq / "seqinfo.ini").write_text("[Sequence]\nname=seqA\nseqLength=3\nimWidth=200\nimHeight=100\n")
    return seq


def _track_run(root, tracker, gt_dir, swap_ids_from_frame=None):
    gt = read_mot(gt_dir / "gt" / "gt.txt")
    run = root / "track" / tracker / gt_dir.name
    with TrackWriter(run, gt_dir.name) as writer:
        for frame, g in gt.groupby("frame"):
            ids = g["id"].to_numpy().copy()
            if swap_ids_from_frame is not None and frame >= swap_ids_from_frame:
                ids = ids[::-1]
            writer.write_frame(int(frame), g[["x", "y", "w", "h"]].to_numpy(), ids, [0] * len(g), [0.9] * len(g), None)
    return run


def test_trackeval_scores_perfect_and_switched_tracks(tmp_path):
    gt_dir = _gt_sequence(tmp_path / "gt")
    runs = [_track_run(tmp_path, "oracle", gt_dir), _track_run(tmp_path, "swapper", gt_dir, swap_ids_from_frame=3)]

    scores = pipeline._tracking_scores(evaluate([gt_dir], runs, tmp_path / "eval", domains=("box",)))

    assert scores["oracle"]["HOTA"] == pytest.approx(100.0)
    assert scores["oracle"]["MOTA"] == pytest.approx(100.0)
    assert scores["oracle"]["IDSW"] == 0
    assert scores["swapper"]["IDSW"] == 2
    assert scores["swapper"]["DetA"] == pytest.approx(100.0)  # boxes are still perfect
    assert scores["swapper"]["AssA"] < 100.0


def test_read_mot_accepts_empty_tracker_output(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    assert read_mot(path).empty


def test_compare_lines_up_reproduced_and_paper_values():
    ours = pd.DataFrame([{"Date": "2025_06_27", "Precision": 91.0, "Recall": 80.0}])
    reference = {"table5": {"2025_06_27": {"Precision": 90.71, "Recall": 83.92}}}

    long = compare("table5", ours, reference).set_index("metric")

    assert long.loc["Precision", "paper"] == pytest.approx(90.71)
    assert long.loc["Recall", "delta"] == pytest.approx(-3.92)


def test_seg_data_yaml_pools_sessions(tmp_path):
    for session in ("2025_06_27", "2025_07_11"):
        for split in ("train", "val", "test"):
            (tmp_path / f"row02_{session}_yolo" / "images" / split).mkdir(parents=True)

    yaml_path = grape_seg.write_data_yaml(
        tmp_path / "complete.yaml", tmp_path, ["2025_06_27", "2025_07_11"], "row02_{session}_yolo", {0: "grape"}
    )

    text = yaml_path.read_text()
    assert text.count("row02_2025_06_27_yolo/images/") == 3
    assert text.count("row02_2025_07_11_yolo/images/") == 3


def test_seg_missing_split_is_reported(tmp_path):
    (tmp_path / "row02_2025_06_27_yolo" / "images" / "train").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="val,test"):
        grape_seg.session_dir(tmp_path, "2025_06_27", "row02_{session}_yolo")


def test_extract_refuses_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="outside"):
        extract(archive, tmp_path / "dest")
    assert not (tmp_path / "outside.txt").exists()


def test_protocol_sessions_match_reference_results():
    import yaml

    from segtrack.paper.report import REFERENCE_PATH

    protocol = pipeline.load_protocol()
    reference = yaml.safe_load(REFERENCE_PATH.read_text())
    assert list(reference["table5"]) == protocol["sessions"]
    assert list(reference["table6"]) == protocol["sessions"]
    assert set(reference["table7"]) == {*protocol["sessions"], "complete"}
