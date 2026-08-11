"""Figures for training curves, tracker comparisons, and sweeps.

Every function takes data and returns axes; saving is the caller's job —
notebooks write to `runs/figures/` (ARCHITECTURE.md §5, §7).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from segtrack.viz.style import PALETTE, color_for_track_id, use_style

_SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list("segtrack_seq_blue", ["#cde2fb", "#104281"])


def training_curves(results_csv: Path | list[Path], ax=None, columns: tuple[str, ...] = ("train/box_loss", "val/box_loss")):
    """Plot Ultralytics `results.csv` curves. Accepts one path or several, to overlay runs."""
    use_style()
    paths = results_csv if isinstance(results_csv, list) else [results_csv]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    for run_i, path in enumerate(paths):
        path = Path(path)
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        run_label = path.parent.name
        for col_i, col in enumerate(columns):
            if col not in df.columns:
                continue
            color = PALETTE[(run_i + col_i) % len(PALETTE)]
            label = f"{run_label}: {col}" if len(paths) > 1 else col
            ax.plot(df["epoch"], df[col], label=label, color=color)

    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    return ax


def tracker_comparison(metrics: pd.DataFrame, metrics_to_show=("HOTA", "MOTA", "IDF1"), domain: str = "box", ax=None):
    """Grouped bar chart: one bar group per tracker, one bar per metric."""
    use_style()
    sub = metrics[(metrics["domain"] == domain) & (metrics["metric"].isin(metrics_to_show))]
    pivot = sub.groupby(["tracker", "metric"])["value"].mean().unstack("metric").reindex(columns=metrics_to_show)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    pivot.plot(kind="bar", ax=ax, color=PALETTE[: len(metrics_to_show)], width=0.8)
    ax.set_ylabel("score")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title=None, frameon=False)
    return ax


def track_gantt(tracks: pd.DataFrame, ax=None):
    """Track id vs frame — contiguous-coverage bars, one row per id, colored by `color_for_track_id`.

    Gaps between segments on the same row are fragmentations; a row that
    starts partway through is a late birth; ID switches show as one physical
    object's motion resuming under a different row.
    """
    use_style()
    matched = tracks[tracks["track_id"] >= 0]
    ids_sorted = sorted(matched["track_id"].unique())

    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(2.5, 0.28 * len(ids_sorted) + 1)))

    for row_i, tid in enumerate(ids_sorted):
        frames = sorted(matched.loc[matched["track_id"] == tid, "frame"].unique())
        color = color_for_track_id(tid)
        start = prev = frames[0]
        for f in frames[1:]:
            if f != prev + 1:
                ax.plot([start, prev], [row_i, row_i], color=color, linewidth=5, solid_capstyle="round")
                start = f
            prev = f
        ax.plot([start, prev], [row_i, row_i], color=color, linewidth=5, solid_capstyle="round")

    ax.set_yticks(range(len(ids_sorted)))
    ax.set_yticklabels(ids_sorted)
    ax.set_xlabel("frame")
    ax.set_ylabel("track id")
    ax.grid(axis="x", alpha=0.5)
    ax.grid(axis="y", visible=False)
    return ax


def sweep_heatmap(sweep_metrics: pd.DataFrame, x: str, y: str, metric: str, ax=None):
    """Sequential-blue heatmap of `metric` over a `y` (rows) x `x` (columns) parameter grid."""
    use_style()
    sub = sweep_metrics[sweep_metrics["metric"] == metric]
    pivot = sub.pivot_table(index=y, columns=x, values="value", aggfunc="mean")

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.values, cmap=_SEQUENTIAL_BLUE, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, label=metric)
    return ax
