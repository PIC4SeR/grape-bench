"""Shared palette and matplotlib rcParams — the only module that picks colors.

`PALETTE` is a colorblind-safe categorical order (8 hues, validated for
adjacent-pair CVD separation). Track ids are unbounded, so beyond 8
simultaneous tracks `color_for_track_id` wraps via hashing — a track's color
still stays fixed for its lifetime, across every frame, figure, and rerun,
which is what actually matters for reading a tracking video (ARCHITECTURE.md §5).
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt

PALETTE: list[str] = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]


def use_style() -> None:
    """Apply the one matplotlib rcParams setup shared by every figure."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#fcfcfb",
            "axes.facecolor": "#fcfcfb",
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": "#0b0b0b",
            "axes.grid": True,
            "grid.color": "#e1e0d9",
            "grid.linewidth": 0.6,
            "text.color": "#0b0b0b",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def color_for_track_id(tid: int) -> tuple[float, float, float]:
    """Deterministic hash of `tid` -> a `PALETTE` color, as an (r, g, b) tuple in [0, 1]."""
    digest = hashlib.sha1(str(int(tid)).encode("ascii")).digest()
    index = digest[0] % len(PALETTE)
    return _hex_to_rgb01(PALETTE[index])
