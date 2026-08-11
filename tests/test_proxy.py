from segtrack.eval.proxy import compute_proxy_metrics
from segtrack.track.artifacts import TrackWriter


def _make_run(tmp_path):
    out_dir = tmp_path / "bytetrack_run" / "seqA"
    with TrackWriter(out_dir, "seqA") as writer:
        # track 1: frames 1-3, contiguous
        # track 2: frames 1-2 then a gap, resuming at frame 4 (a fragment)
        writer.write_frame(1, [[0, 0, 10, 10], [20, 20, 10, 10]], [1, 2], [0, 0], [0.9, 0.8], [None, None])
        writer.write_frame(2, [[1, 0, 10, 10], [21, 20, 10, 10]], [1, 2], [0, 0], [0.9, 0.8], [None, None])
        writer.write_frame(3, [[2, 0, 10, 10]], [1], [0], [0.9], [None])
        writer.write_frame(4, [[3, 0, 10, 10], [23, 20, 10, 10]], [1, 2], [0, 0], [0.9, 0.8], [None, None])
    return out_dir


def test_compute_proxy_metrics(tmp_path):
    run_dir = _make_run(tmp_path)

    df = compute_proxy_metrics(run_dir)

    assert set(df["sequence"]) == {"seqA"}
    assert set(df["tracker"]) == {"bytetrack_run"}
    assert set(df["domain"]) == {"proxy"}

    values = dict(zip(df["metric"], df["value"]))
    assert values["fragment_count"] == 1  # track 2 has one gap (frame 3 missing)
    assert values["track_length_max"] == 4  # track 1 spans frames 1-4
    assert values["mean_simultaneous_tracks"] > 0
