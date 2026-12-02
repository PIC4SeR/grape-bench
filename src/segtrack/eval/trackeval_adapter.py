"""HOTA / CLEAR / Identity via TrackEval — box (headline) + mask (secondary).

TrackEval's on-disk conventions (a `gt/<seq>/gt/gt.txt` + `trackers/<tracker>
/data/<seq>.txt` tree) are materialized here and nowhere else — nothing
downstream needs to know about them (ARCHITECTURE.md §5).

Two deliberate simplifications given this bench has one detection class:
  - `SKIP_SPLIT_FOL=True` + an explicit `SEQ_INFO` dict sidesteps TrackEval's
    benchmark/split/seqmap machinery, which assumes a MOT-style
    `<benchmark>-<split>/<seq>` folder layout we don't have.
  - The §4.5 tidy schema has no class column, so every GT/track row is
    remapped to TrackEval's single default class ("pedestrian") before
    scoring — evaluation is class-pooled, not per-class.

Mask-domain (MOTSChallenge) object ids follow the upstream convention of
`class_id * 1000 + track_id` to keep ids unique; `_MOTS_CLASS_ID` picks the
class TrackEval's MOTSChallenge dataset treats as "pedestrian".
"""

from __future__ import annotations

import configparser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from segtrack.data.mot import read_mot, write_mot
from segtrack.track.artifacts import load_masks, load_tracks, to_mot
from segtrack.utils.logging import get_logger

logger = get_logger(__name__)

_BOX_CLASS_ID = 1
_MOTS_CLASS_ID = 2


def _seq_len(gt_dir: Path) -> int:
    ini = configparser.ConfigParser()
    ini.read(gt_dir / "seqinfo.ini")
    return int(ini["Sequence"]["seqLength"])


def _tracker_name_for(run_dir: Path) -> str:
    return Path(run_dir).parent.name


def _flatten_results(output_res: dict, dataset_name: str, domain: str) -> pd.DataFrame:
    rows = []
    for tracker_name, tracker_res in output_res[dataset_name].items():
        for seq_name, per_class in tracker_res.items():
            if seq_name == "COMBINED_SEQ":
                continue
            for per_metric in per_class.values():
                for metric_name, fields in per_metric.items():
                    if metric_name == "Count":
                        continue
                    for field_name, value in fields.items():
                        arr = np.asarray(value, dtype=float)
                        if arr.size == 0:
                            continue
                        rows.append(
                            {
                                "sequence": seq_name,
                                "tracker": tracker_name,
                                "domain": domain,
                                "metric": field_name,
                                "value": float(arr.mean()),
                            }
                        )
    return pd.DataFrame(rows, columns=["sequence", "tracker", "domain", "metric", "value"])


def _metrics_list():
    import trackeval

    quiet = {"PRINT_CONFIG": False}
    return [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)]


def _run_evaluator(dataset) -> dict:
    import trackeval

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        {
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
        }
    )
    evaluator = trackeval.Evaluator(eval_config)
    output_res, _ = evaluator.evaluate([dataset], _metrics_list())
    return output_res


def _materialize_box_tree(gt_dirs: list[Path], track_run_dirs: list[Path], root: Path) -> tuple[dict, list[str]]:
    root = Path(root)
    gt_root, trackers_root = root / "gt", root / "trackers"
    seq_info = {}

    for gt_dir in gt_dirs:
        gt_dir = Path(gt_dir)
        seq = gt_dir.name
        seq_info[seq] = _seq_len(gt_dir)  # TrackEval: {sequence: number of frames}

        gt_df = read_mot(gt_dir / "gt" / "gt.txt")
        gt_df["cls"] = _BOX_CLASS_ID
        dest = gt_root / seq / "gt"
        dest.mkdir(parents=True, exist_ok=True)
        write_mot(gt_df, dest / "gt.txt")

    tracker_names = set()
    for run_dir in track_run_dirs:
        run_dir = Path(run_dir)
        tracker_name = _tracker_name_for(run_dir)
        tracker_names.add(tracker_name)
        track_df = read_mot(to_mot(run_dir))
        dest = trackers_root / tracker_name / "data"
        dest.mkdir(parents=True, exist_ok=True)
        write_mot(track_df, dest / f"{run_dir.name}.txt")

    return seq_info, sorted(tracker_names)


def _run_box_eval(gt_dirs: list[Path], track_run_dirs: list[Path], work_dir: Path) -> pd.DataFrame:
    import trackeval

    seq_info, tracker_names = _materialize_box_tree(gt_dirs, track_run_dirs, work_dir)
    if not seq_info or not tracker_names:
        return pd.DataFrame(columns=["sequence", "tracker", "domain", "metric", "value"])

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(work_dir / "gt"),
            "TRACKERS_FOLDER": str(work_dir / "trackers"),
            "TRACKERS_TO_EVAL": tracker_names,
            "TRACKER_SUB_FOLDER": "data",
            "CLASSES_TO_EVAL": ["pedestrian"],
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": seq_info,
            "PRINT_CONFIG": False,
            "DO_PREPROC": False,
        }
    )
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    output_res = _run_evaluator(dataset)
    return _flatten_results(output_res, dataset.get_name(), domain="box")


def _mots_lines(frame_ids: pd.Series, obj_ids: pd.Series, masks: dict, key_fmt) -> list[str]:
    lines = []
    for frame, obj_id in zip(frame_ids, obj_ids):
        rle = masks.get(key_fmt(frame, obj_id))
        if rle is None:
            continue
        h, w = rle["size"]
        mots_id = _MOTS_CLASS_ID * 1000 + int(obj_id)
        lines.append(f"{int(frame)} {mots_id} {_MOTS_CLASS_ID} {h} {w} {rle['counts']}")
    return lines


def _materialize_mask_tree(gt_dirs: list[Path], track_run_dirs: list[Path], root: Path) -> tuple[dict, list[str]]:
    root = Path(root)
    gt_root, trackers_root = root / "gt", root / "trackers"
    seq_info = {}

    for gt_dir in gt_dirs:
        gt_dir = Path(gt_dir)
        seq = gt_dir.name
        seq_info[seq] = _seq_len(gt_dir)  # TrackEval: {sequence: number of frames}

        gt_df = read_mot(gt_dir / "gt" / "gt.txt")
        with open(gt_dir / "gt" / "masks.json") as f:
            masks = json.load(f)
        lines = _mots_lines(gt_df["frame"], gt_df["id"], masks, lambda fr, oid: f"{int(fr)}:{int(oid)}")

        dest = gt_root / seq / "gt"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "gt.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    tracker_names = set()
    for run_dir in track_run_dirs:
        run_dir = Path(run_dir)
        tracker_name = _tracker_name_for(run_dir)
        tracker_names.add(tracker_name)

        tracks = load_tracks(run_dir)
        matched = tracks[tracks["track_id"] >= 0]
        masks = load_masks(run_dir)
        lines = _mots_lines(matched["frame"], matched["track_id"], masks, lambda fr, oid: f"{int(fr)}:{int(oid)}")

        dest = trackers_root / tracker_name / "data"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{run_dir.name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    return seq_info, sorted(tracker_names)


def _run_mask_eval(gt_dirs: list[Path], track_run_dirs: list[Path], work_dir: Path) -> pd.DataFrame:
    import trackeval

    seq_info, tracker_names = _materialize_mask_tree(gt_dirs, track_run_dirs, work_dir)
    if not seq_info or not tracker_names:
        return pd.DataFrame(columns=["sequence", "tracker", "domain", "metric", "value"])

    dataset_config = trackeval.datasets.MOTSChallenge.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(work_dir / "gt"),
            "TRACKERS_FOLDER": str(work_dir / "trackers"),
            "TRACKERS_TO_EVAL": tracker_names,
            "TRACKER_SUB_FOLDER": "data",
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": seq_info,
            "PRINT_CONFIG": False,
        }
    )
    dataset = trackeval.datasets.MOTSChallenge(dataset_config)
    output_res = _run_evaluator(dataset)
    return _flatten_results(output_res, dataset.get_name(), domain="mask")


def evaluate(
    gt_dirs: list[Path],
    track_run_dirs: list[Path],
    out_dir: Path,
    domains: tuple[str, ...] = ("box", "mask"),
) -> pd.DataFrame:
    """Score every tracking run in `track_run_dirs` against `gt_dirs` and write `out_dir/metrics.csv`.

    Trackers are grouped by `run_dir.parent.name` (the tracking run name),
    sequences by `run_dir.name` — so passing multiple trackers' run dirs for
    the same sequences produces one directly comparable tidy frame.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_trackeval_work"

    frames = []
    if "box" in domains:
        logger.info("scoring box domain (MotChallenge2DBox)")
        frames.append(_run_box_eval(gt_dirs, track_run_dirs, work_dir / "box"))
    if "mask" in domains:
        logger.info("scoring mask domain (MOTSChallenge)")
        frames.append(_run_mask_eval(gt_dirs, track_run_dirs, work_dir / "mask"))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["sequence", "tracker", "domain", "metric", "value"]
    )
    df.to_csv(out_dir / "metrics.csv", index=False)
    return df
