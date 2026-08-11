from segtrack.config import dump_resolved, load_config


def test_load_config_overrides_are_yaml_typed(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("epochs: 10\nname: foo\nnested:\n  a: 1\n")

    cfg = load_config(cfg_path, ["epochs=200", "nested.a=5", "imgsz=[640,640]"])

    assert cfg["epochs"] == 200 and isinstance(cfg["epochs"], int)
    assert cfg["nested"]["a"] == 5
    assert cfg["imgsz"] == [640, 640]
    assert cfg["name"] == "foo"


def test_load_config_none_path_starts_from_overrides_only():
    cfg = load_config(None, ["a.b=1"])
    assert cfg == {"a": {"b": 1}}


def test_dump_resolved_includes_git_sha_and_dirty_flag(tmp_path):
    out_path = dump_resolved({"epochs": 5}, tmp_path, extra={"weights": "best.pt"})

    assert out_path == tmp_path / "resolved_config.yaml"
    text = out_path.read_text()
    assert "git_sha" in text
    assert "git_dirty" in text
    assert "weights: best.pt" in text
