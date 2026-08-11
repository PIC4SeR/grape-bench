import numpy as np
import pandas as pd

from segtrack.data.mot import mask_iou, polygons_to_rle, read_mot, rle_to_mask, write_mot


def test_polygon_to_rle_roundtrip():
    poly = [10, 10, 50, 10, 50, 40, 10, 40]  # 40x30 rectangle
    rle = polygons_to_rle([poly], 60, 60)

    mask = rle_to_mask(rle)

    assert mask.shape == (60, 60)
    assert mask.dtype == bool
    assert mask.sum() == 40 * 30


def test_mask_iou_self_and_disjoint():
    poly_a = [0, 0, 10, 0, 10, 10, 0, 10]
    poly_b = [20, 20, 30, 20, 30, 30, 20, 30]
    rle_a = polygons_to_rle([poly_a], 40, 40)
    rle_b = polygons_to_rle([poly_b], 40, 40)

    assert mask_iou(rle_a, rle_a) == 1.0
    assert mask_iou(rle_a, rle_b) == 0.0


def test_write_read_mot_roundtrip(tmp_path):
    df = pd.DataFrame(
        [[1, 1, 10.0, 10.0, 5.0, 5.0, 0.9, -1, -1, -1]],
        columns=["frame", "track_id", "x", "y", "w", "h", "conf", "_a", "_b", "_c"],
    )
    path = tmp_path / "seq.txt"

    write_mot(df, path)
    back = read_mot(path)

    assert path.read_text().strip() == "1,1,10.0,10.0,5.0,5.0,0.9,-1,-1,-1"
    assert back.loc[0, "track_id"] == 1
    assert back.loc[0, "x"] == 10.0
    assert back["frame"].dtype == np.int32


def test_read_mot_infers_gt_columns_by_width(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,0,10,10,5,5,1,0,1.0\n")

    back = read_mot(path)

    assert list(back.columns) == ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]
    assert back.loc[0, "cls"] == 0
