"""Steps of the paper reproduction: prepare data, then Tables 5, 6 and 7.

Every step is restartable: finished training runs, tracking outputs and
metric files are reused, so an interrupted reproduction continues where it
stopped. `force=True` recomputes metrics and tracking (not training; delete a
run directory to retrain it).

Layout (`Workspace`)::

    <data_dir>/GRAPE-Track/      released GRAPE-Track (fetch step)
    <data_dir>/GRAPE-Seg/        released GRAPE-Seg (fetch step)
    <data_dir>/weights/          pretrained YOLOv8n weights
    <data_dir>/prepared/         derived datasets (prepare step)
    <out_dir>/train/<run>/       Ultralytics training runs
    <out_dir>/track/<session>/<tracker>/<sequence>/
    <out_dir>/metrics/*.json     one file per scored model / session
    <out_dir>/table{5,6,7}.csv, report.md, environment.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from segtrack.config import load_config
from segtrack.data import grape_seg, grape_track
from segtrack.paths import REPO_ROOT
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)

PROTOCOL_PATH = REPO_ROOT / "configs" / "paper" / "protocol.yaml"

# --smoke: exercise every step end to end on CPU in minutes. Only the
# plumbing is checked; the resulting numbers mean nothing.
SMOKE_TRAIN = {
    "epochs": 1,
    "imgsz": 320,
    "batch": 4,
    "workers": 0,
    "fraction": 0.05,
    "plots": False,
    "amp": False,
    "device": "cpu",
}
SMOKE_PREDICT = {"imgsz": 320, "device": "cpu"}
SMOKE_EVAL = {"imgsz": 320, "batch": 8, "device": "cpu", "workers": 0}


class StepError(RuntimeError):
    """A step cannot run; the message says what to do."""


@dataclass
class Workspace:
    data_dir: Path
    out_dir: Path

    @property
    def track_raw(self) -> Path:
        return self.data_dir / "GRAPE-Track"

    @property
    def seg_raw(self) -> Path:
        return self.data_dir / "GRAPE-Seg"

    @property
    def weights(self) -> Path:
        return self.data_dir / "weights"

    @property
    def prepared(self) -> Path:
        return self.data_dir / "prepared"

    def det_data(self, session: str) -> Path:
        return self.prepared / "grape_track_det" / session / "data.yaml"

    def mot_dir(self, sequence_name: str) -> Path:
        return self.prepared / "grape_track_mot" / sequence_name

    def seg_data(self, experiment: str) -> Path:
        return self.prepared / "grape_seg" / f"{experiment}.yaml"

    def metrics(self, name: str) -> Path:
        return self.out_dir / "metrics" / f"{name}.json"


@dataclass
class Settings:
    sessions: list[str]
    smoke: bool = False
    device: str | None = None
    force: bool = False
    extra_train: dict = field(default_factory=dict)


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- prepare


def prepare(ws: Workspace, protocol: dict, sessions: list[str]) -> list[dict]:
    """Build the per-session detection datasets, the MOT test sequences and the
    GRAPE-Seg data.yaml files. Writes `<prepared>/preparation.json`."""
    gt = protocol["grape_track"]
    names = gt["class_names"]
    fixes = gt.get("fixes", {})
    records: list[dict] = []

    if not ws.track_raw.exists():
        raise StepError(f"GRAPE-Track not found at {ws.track_raw}. Run the fetch step first.")
    track_root = grape_track.find_root(ws.track_raw)
    eval_sections = gt["splits"][protocol["tracking"]["eval_split"]]
    for session in sessions:
        logger.info("preparing GRAPE-Track session %s", session)
        out = ws.det_data(session).parent
        _, recs = grape_track.build_detection_dataset(track_root, out, session, gt["splits"], names, fixes)
        records += recs
        for section in eval_sections:
            _, rec = grape_track.build_mot_sequence(
                track_root, ws.prepared / "grape_track_mot", section, session, names, fixes
            )
            records.append(rec)

    seg = protocol["segmentation"]
    if ws.seg_raw.exists():
        seg_root = grape_seg.find_root(ws.seg_raw, seg["session_dir"])
        for experiment, members in _seg_experiments(seg, sessions).items():
            grape_seg.write_data_yaml(ws.seg_data(experiment), seg_root, members, seg["session_dir"], seg["class_names"])
            records.append({"sequence": f"GRAPE-Seg/{experiment}", "split": "seg", "sessions": members, "notes": []})
    else:
        logger.warning("GRAPE-Seg not found at %s; Table 7 cannot run until it is fetched", ws.seg_raw)

    ws.prepared.mkdir(parents=True, exist_ok=True)
    (ws.prepared / "preparation.json").write_text(json.dumps(records, indent=2))
    reported = set()
    for rec in records:
        for note in rec.get("notes", []):
            if (rec["sequence"], note) not in reported:
                reported.add((rec["sequence"], note))
                logger.warning("%s: %s", rec["sequence"], note)
    return records


def _seg_experiments(seg: dict, sessions: list[str]) -> dict[str, list[str]]:
    experiments = {s: [s] for s in sessions} if seg.get("per_session", True) else {}
    if seg.get("complete", True):
        experiments["complete"] = list(sessions)
    return experiments


def preflight(ws: Workspace, protocol: dict, settings: Settings, tables: list[str]) -> None:
    """Fail before any training if an input of the requested tables is missing."""
    missing = []
    if "5" in tables or "6" in tables:
        missing += [p for p in (ws.det_data(s) for s in settings.sessions) if not p.exists()]
    if "7" in tables:
        experiments = _seg_experiments(protocol["segmentation"], settings.sessions)
        missing += [p for p in (ws.seg_data(e) for e in experiments) if not p.exists()]
    if missing:
        listed = "\n  ".join(str(p) for p in missing)
        hint = " Use `--tables 5 6` to skip Table 7." if "7" in tables and not ws.seg_raw.exists() else ""
        raise StepError(f"inputs missing — fetch the datasets, then run prepare:\n  {listed}\n{hint}")
    if "5" in tables or "7" in tables:
        _check_device(settings)


# ---------------------------------------------------------------- helpers


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise StepError(f"{path} not found. {hint}")
    return path


def _check_device(settings: Settings) -> None:
    if settings.smoke or settings.device is not None:
        return
    import torch

    if not torch.cuda.is_available():
        raise StepError(
            "No CUDA GPU is visible. The paper's results were produced on an NVIDIA GPU; "
            "use `pixi run -e gpu ...` on a machine with one, run `--smoke` to only test the "
            "pipeline, or pass `--device cpu` to train on CPU anyway (days)."
        )


def _train_overrides(settings: Settings) -> dict:
    overrides = dict(SMOKE_TRAIN) if settings.smoke else {}
    if settings.device is not None:
        overrides["device"] = settings.device
    overrides.update(settings.extra_train)
    return overrides


def _eval_overrides(settings: Settings) -> dict:
    overrides = dict(SMOKE_EVAL) if settings.smoke else {}
    if settings.device is not None:
        overrides["device"] = settings.device
    return overrides


def _train_and_score(ws: Workspace, settings: Settings, recipe_path: str, name: str, data_yaml: Path, split: str) -> dict:
    from segtrack.train.trainer import evaluate_split, train

    metrics_path = ws.metrics(name)
    if metrics_path.exists() and not settings.force:
        return json.loads(metrics_path.read_text())

    recipe = load_config(REPO_ROOT / recipe_path)
    ws.weights.mkdir(parents=True, exist_ok=True)
    cfg = {**recipe, "name": name, "model": str(ws.weights / recipe["model"]), **_train_overrides(settings)}
    run_dir = train(cfg, data_yaml, project_dir=ws.out_dir / "train")

    best = run_dir / "weights" / "best.pt"
    metrics = evaluate_split(best, data_yaml, split, project=str(ws.out_dir / "val"), name=name, **_eval_overrides(settings))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


# ---------------------------------------------------------------- Table 5


TABLE5_COLUMNS = {
    "Precision": "box_precision",
    "Recall": "box_recall",
    "mAP50": "box_map50",
    "mAP75": "box_map75",
    "mAP50-95": "box_map50_95",
}


def table5(ws: Workspace, protocol: dict, settings: Settings) -> pd.DataFrame:
    """One YOLOv8n detector per session, scored on the GRAPE-Track test section (percent)."""
    _check_device(settings)
    det = protocol["detection"]
    rows = []
    for session in settings.sessions:
        data_yaml = _require(ws.det_data(session), "Run the prepare step first.")
        logger.info("Table 5 — session %s", session)
        m = _train_and_score(ws, settings, det["recipe"], f"det_{session}", data_yaml, det["eval_split"])
        rows.append({"Date": session, **{col: 100 * m[key] for col, key in TABLE5_COLUMNS.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(ws.out_dir / "table5.csv", index=False)
    return df


# ---------------------------------------------------------------- Table 6


TABLE6_COLUMNS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]


def table6(ws: Workspace, protocol: dict, settings: Settings) -> pd.DataFrame:
    """BoT-SORT and ByteTrack over each session's test sequence, with that session's detector."""
    from segtrack.config import dump_resolved
    from segtrack.eval.trackeval_adapter import evaluate
    from segtrack.track.runner import run_tracking

    trk = protocol["tracking"]
    sections = protocol["grape_track"]["splits"][trk["eval_split"]]
    predict = {**trk.get("predict", {}), **(SMOKE_PREDICT if settings.smoke else {})}
    if settings.device is not None:
        predict["device"] = settings.device

    rows = []
    for session in settings.sessions:
        logger.info("Table 6 — session %s", session)
        metrics_path = ws.metrics(f"track_{session}")
        if metrics_path.exists() and not settings.force:
            scores = json.loads(metrics_path.read_text())
        else:
            weights = _require(
                ws.out_dir / "train" / f"det_{session}" / "weights" / "best.pt",
                "Table 6 uses the Table 5 detectors; run table5 first.",
            )
            gt_dirs = [
                _require(ws.mot_dir(f"{section}_{session}"), "Run the prepare step first.") for section in sections
            ]
            run_dirs = []
            for tracker, tracker_cfg in trk["trackers"].items():
                for gt_dir in gt_dirs:
                    out = ws.out_dir / "track" / session / tracker / gt_dir.name
                    if settings.force or not (out / "tracks.parquet").exists():
                        dump_resolved(
                            {"tracker_cfg": tracker_cfg, **predict}, out, extra={"weights": str(weights)}
                        )
                        run_tracking(
                            weights, gt_dir / "img1", REPO_ROOT / tracker_cfg, out, sequence_name=gt_dir.name, **predict
                        )
                    run_dirs.append(out)
            tidy = evaluate(gt_dirs, run_dirs, ws.out_dir / "eval" / f"track_{session}", domains=("box",))
            scores = _tracking_scores(tidy)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(scores, indent=2))
        for tracker in trk["trackers"]:
            rows.append({"Date": session, "Tracker": tracker, **scores[tracker]})
    df = pd.DataFrame(rows, columns=["Date", "Tracker", *TABLE6_COLUMNS])
    df.to_csv(ws.out_dir / "table6.csv", index=False)
    return df


def _tracking_scores(tidy: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Tidy TrackEval output → {tracker: {HOTA, DetA, AssA, MOTA, IDF1 (percent), IDSW (count)}}.

    With several test sequences per session, values are averaged (counts summed).
    """
    box = tidy[(tidy["domain"] == "box") & (tidy["metric"].isin(TABLE6_COLUMNS))]
    scores: dict[str, dict[str, float]] = {}
    for tracker, group in box.groupby("tracker"):
        agg = group.groupby("metric")["value"]
        means, sums = agg.mean(), agg.sum()
        scores[tracker] = {m: (float(sums[m]) if m == "IDSW" else 100 * float(means[m])) for m in TABLE6_COLUMNS}
    return scores


# ---------------------------------------------------------------- Table 7


TABLE7_COLUMNS = {
    "Box mAP50-95": "box_map50_95",
    "Box mAP50": "box_map50",
    "Box P": "box_precision",
    "Box R": "box_recall",
    "Mask mAP50-95": "mask_map50_95",
    "Mask mAP50": "mask_map50",
    "Mask P": "mask_precision",
    "Mask R": "mask_recall",
}


def table7(ws: Workspace, protocol: dict, settings: Settings) -> pd.DataFrame:
    """YOLOv8n-seg per GRAPE-Seg session, plus one on all sessions pooled (fractions)."""
    _check_device(settings)
    seg = protocol["segmentation"]
    rows = []
    for experiment in _seg_experiments(seg, settings.sessions):
        data_yaml = _require(ws.seg_data(experiment), "Fetch GRAPE-Seg, then run the prepare step.")
        logger.info("Table 7 — %s", experiment)
        m = _train_and_score(ws, settings, seg["recipe"], f"seg_{experiment}", data_yaml, seg["eval_split"])
        rows.append({"Dataset": experiment, **{col: m[key] for col, key in TABLE7_COLUMNS.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(ws.out_dir / "table7.csv", index=False)
    return df
