from segtrack.track.artifacts import TrackWriter, load_masks, load_tracks, to_mot


def test_track_writer_roundtrip(tmp_path):
    out_dir = tmp_path / "run1" / "seqA"
    with TrackWriter(out_dir, "seqA") as writer:
        for frame in range(1, 4):
            boxes = [[10 + frame, 10, 20, 20]]
            writer.write_frame(frame, boxes, [1], [0], [0.9], [{"size": [100, 100], "counts": "abc"}])

    tracks = load_tracks(out_dir)
    assert len(tracks) == 3
    assert set(tracks.columns) == {"frame", "track_id", "cls", "conf", "x", "y", "w", "h"}
    assert tracks["frame"].tolist() == [1, 2, 3]

    masks = load_masks(out_dir)
    assert set(masks) == {"1:1", "2:1", "3:1"}

    mot_path = to_mot(out_dir)
    assert mot_path.name == "seqA.txt"
    lines = mot_path.read_text().strip().splitlines()
    assert len(lines) == 3
    assert lines[0].split(",")[:2] == ["1", "1"]


def test_writer_skips_masks_that_are_none(tmp_path):
    out_dir = tmp_path / "run1" / "seqB"
    with TrackWriter(out_dir, "seqB") as writer:
        writer.write_frame(1, [[0, 0, 10, 10], [5, 5, 8, 8]], [1, 2], [0, 0], [0.5, 0.6], [None, {"size": [10, 10], "counts": "x"}])

    masks = load_masks(out_dir)
    assert set(masks) == {"1:2"}
    assert len(load_tracks(out_dir)) == 2


def test_to_mot_regenerates_from_parquet_if_txt_missing(tmp_path):
    out_dir = tmp_path / "run1" / "seqC"
    with TrackWriter(out_dir, "seqC") as writer:
        writer.write_frame(1, [[0, 0, 10, 10]], [1], [0], [0.5], [None])
    (out_dir / "seqC.txt").unlink()

    mot_path = to_mot(out_dir)

    assert mot_path.exists()
    assert mot_path.read_text().strip() == "1,1,0.0,0.0,10.0,10.0,0.5,-1,-1,-1"
