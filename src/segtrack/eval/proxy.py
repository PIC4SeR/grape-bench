"""Ground-truth-free tracking diagnostics for tuning before GT exists.

Returns the same tidy (sequence, tracker, domain, metric, value) columns as
`eval/trackeval_adapter.evaluate` (ARCHITECTURE.md §4.5, §8), so a plot or
CSV built for one works unchanged for the other.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from segtrack.track.artifacts import load_tracks

DOMAIN = "proxy"


def _sequence_tracker_from(run_dir: Path) -> tuple[str, str]:
    run_dir = Path(run_dir)
    return run_dir.name, run_dir.parent.name


def track_length_stats(tracks: pd.DataFrame) -> dict[str, float]:
    lengths = tracks[tracks["track_id"] >= 0].groupby("track_id")["frame"].nunique()
    if lengths.empty:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(lengths.mean()),
        "median": float(lengths.median()),
        "min": float(lengths.min()),
        "max": float(lengths.max()),
    }


def id_churn_per_frame(tracks: pd.DataFrame) -> float:
    """Mean count of track ids starting or ending per interior frame.

    High churn relative to `mean_simultaneous_tracks` means IDs are being
    dropped and re-assigned rather than held — a proxy for ID switches.
    """
    matched = tracks[tracks["track_id"] >= 0]
    if matched.empty:
        return 0.0
    frames = sorted(matched["frame"].unique())
    if len(frames) <= 1:
        return 0.0
    spans = matched.groupby("track_id")["frame"].agg(["min", "max"])
    churn = spans["min"].value_counts().add(spans["max"].value_counts(), fill_value=0)
    interior = churn.drop(index=[frames[0], frames[-1]], errors="ignore")
    return float(interior.sum() / len(frames))


def fragment_count(tracks: pd.DataFrame) -> int:
    """Number of gaps in per-id frame coverage — a track id resumed after a hole."""
    matched = tracks[tracks["track_id"] >= 0]
    fragments = 0
    for _, frames in matched.groupby("track_id")["frame"]:
        ordered = sorted(frames.unique())
        fragments += sum(1 for a, b in zip(ordered, ordered[1:]) if b - a > 1)
    return fragments


def mean_simultaneous_tracks(tracks: pd.DataFrame) -> float:
    matched = tracks[tracks["track_id"] >= 0]
    if matched.empty:
        return 0.0
    return float(matched.groupby("frame")["track_id"].nunique().mean())


def compute_proxy_metrics(run_dir: Path) -> pd.DataFrame:
    """Run every proxy diagnostic on one `runs/track/<run>/<sequence>/` dir, tidy long form."""
    run_dir = Path(run_dir)
    tracks = load_tracks(run_dir)
    sequence, tracker = _sequence_tracker_from(run_dir)

    def row(metric: str, value: float) -> dict:
        return {"sequence": sequence, "tracker": tracker, "domain": DOMAIN, "metric": metric, "value": value}

    rows = [row(f"track_length_{stat}", value) for stat, value in track_length_stats(tracks).items()]
    rows.append(row("id_churn_per_frame", id_churn_per_frame(tracks)))
    rows.append(row("fragment_count", float(fragment_count(tracks))))
    rows.append(row("mean_simultaneous_tracks", mean_simultaneous_tracks(tracks)))

    return pd.DataFrame(rows)
