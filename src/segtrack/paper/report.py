"""Reproduced vs reported numbers for Tables 5-7, plus the environment they ran in."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import pandas as pd
import yaml

from segtrack.config import _git_dirty, git_sha
from segtrack.paths import REPO_ROOT

REFERENCE_PATH = REPO_ROOT / "configs" / "paper" / "reference_results.yaml"

_TABLES = {
    "table5": ("Table 5 — Detection on the GRAPE-Track test section (%)", ["Date"], "{:.2f}"),
    "table6": ("Table 6 — Tracking on GRAPE-Track (%; ID switches as counts)", ["Date", "Tracker"], "{:.2f}"),
    "table7": ("Table 7 — Segmentation on GRAPE-Seg (fractions)", ["Dataset"], "{:.3f}"),
}


def environment() -> dict:
    """Versions and hardware relevant to reproducing the numbers."""
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "git_sha": git_sha(short=False),
        "git_dirty": _git_dirty(),
        "python": platform.python_version(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "platform": platform.platform(),
    }


def _reference_frame(table: str, reference: dict) -> pd.DataFrame:
    rows = []
    for key, values in reference.get(table, {}).items():
        if table == "table6":
            for tracker, metrics in values.items():
                rows.append({"Date": str(key), "Tracker": tracker, **metrics})
        else:
            rows.append({_TABLES[table][1][0]: str(key), **values})
    return pd.DataFrame(rows)


def compare(table: str, ours: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Long frame: one row per (row keys, metric) with reproduced, paper, delta."""
    keys = _TABLES[table][1]
    ref = _reference_frame(table, reference)
    ours = ours.astype({k: str for k in keys})
    long_ours = ours.melt(id_vars=keys, var_name="metric", value_name="reproduced")
    if ref.empty:
        long_ours["paper"] = float("nan")
    else:
        long_ref = ref.melt(id_vars=keys, var_name="metric", value_name="paper")
        long_ours = long_ours.merge(long_ref, on=[*keys, "metric"], how="left")
    long_ours["delta"] = long_ours["reproduced"] - long_ours["paper"]
    return long_ours


def _markdown(table: str, ours: pd.DataFrame, reference: dict) -> str:
    title, keys, fmt = _TABLES[table]
    long = compare(table, ours, reference)

    def cell(row) -> str:
        f = "{:.0f}" if row["metric"] == "IDSW" else fmt
        text = f.format(row["reproduced"])
        if pd.notna(row["paper"]):
            text += f" ({f.format(row['paper'])}, {'+' if row['delta'] >= 0 else ''}{f.format(row['delta'])})"
        return text

    long["cell"] = long.apply(cell, axis=1)
    wide = long.pivot_table(index=keys, columns="metric", values="cell", aggfunc="first", sort=False)
    metrics = [c for c in ours.columns if c not in keys]
    wide = wide[metrics].reset_index()

    header = "| " + " | ".join([*keys, *metrics]) + " |"
    sep = "|" + "|".join(["---"] * (len(keys) + len(metrics))) + "|"
    lines = [f"## {title}", "", "Each cell: reproduced (paper, difference).", "", header, sep]
    for _, row in wide.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in [*keys, *metrics]) + " |")
    return "\n".join(lines)


def write_report(out_dir: Path, smoke: bool = False) -> Path:
    """Write `out_dir/report.md` and `out_dir/environment.json` from the table CSVs present."""
    out_dir = Path(out_dir)
    reference = yaml.safe_load(REFERENCE_PATH.read_text())
    env = environment()
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))

    parts = ["# GRAPE paper reproduction report", ""]
    if smoke:
        parts += [
            "> **Smoke run.** One epoch on a few images, on CPU: this only checks that every step runs.",
            "> The numbers below are not comparable to the paper.",
            "",
        ]
    parts += [
        f"- Code: `{env['git_sha']}`{' (uncommitted changes)' if env['git_dirty'] else ''}",
        f"- Ultralytics {env['ultralytics']}, PyTorch {env['torch']}, CUDA {env['cuda']}, GPU: {env['gpu'] or 'none'}",
        "- Paper: Ultralytics 8.3.161, PyTorch 2.11.0+cu130, CUDA 13.2, NVIDIA GeForce RTX 3090",
        "",
        "GPU training is not bit-for-bit deterministic, so small differences from the paper are expected.",
        "",
    ]
    found = False
    for table in _TABLES:
        csv = out_dir / f"{table}.csv"
        if csv.exists():
            found = True
            parts += [_markdown(table, pd.read_csv(csv, dtype={"Date": str, "Dataset": str}), reference), ""]
    if not found:
        parts.append("No tables have been produced yet.")

    report = out_dir / "report.md"
    report.write_text("\n".join(parts) + "\n")
    return report
