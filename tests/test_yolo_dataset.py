from pathlib import Path

import segtrack.paths as paths
from segtrack.data.yolo_dataset import compute_stats, list_images, load_data_yaml

FIXTURES = Path(__file__).parent / "fixtures"


def test_compute_stats_on_fixture_dataset(monkeypatch):
    monkeypatch.setattr(paths, "DATA_ROOT", FIXTURES)
    cfg = load_data_yaml(FIXTURES / "yolo_dataset.yaml")

    images = list_images(cfg, "train")
    assert len(images) == 2

    stats = compute_stats(cfg, "train")
    assert stats.n_images == 2
    assert stats.n_labeled_images == 2
    assert stats.instance_counts == {0: 2, 1: 1}
    assert stats.class_names == {0: "grape_bunch", 1: "leaf"}
    assert len(stats.area_fraction[0]) == 2
