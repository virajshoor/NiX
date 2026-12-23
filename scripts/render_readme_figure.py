#!/usr/bin/env python3
"""Render the README's real-data before/after figure.

The figure uses a committed PhysioNet recording. The top panel is the raw
trace; the bottom panel is the same samples with NiX labels shaded. NiX does not
modify the signal, so "after" means "after labeling", not "after cleaning".

Usage::

    uv sync --extra docs
    uv run python scripts/render_readme_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from nix import detect_artifacts, read_recording  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RECORDING = ROOT / "examples" / "data" / "S001R01.edf"
OUTPUT = ROOT / "assets" / "nix-before-after.png"

BG = "#050916"
PANEL = "#0c1529"
TEXT = "#ebf4ff"
MUTED = "#8395b1"
GRID = "#19273e"
VIOLET = "#a78bfa"
AMBER = "#fbbf24"
ROSE = "#fb7185"
ORANGE = "#fb923c"

FAMILY_COLORS = {"eye": VIOLET, "muscle": ROSE, "motion": AMBER, "fault": ORANGE}

CHANNEL = "Fp1"
WINDOW = (8.0, 20.0)


def _style(axis, title: str, subtitle: str, title_color: str) -> None:
    axis.set_facecolor(PANEL)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.set_axisbelow(True)
    axis.set_title(
        f"{title}  ·  {subtitle}",
        loc="left",
        color=title_color,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )


def render(output: Path = OUTPUT) -> Path:
    rec = read_recording(RECORDING)
    labels = [lab for lab in detect_artifacts(rec) if CHANNEL in lab.channels]

    index = rec.channel_index(CHANNEL)
    start, end = WINDOW
    mask = (rec.times >= start) & (rec.times <= end)
    times = rec.times[mask]
    signal = rec.data[index, mask]
    visible = [lab for lab in labels if lab.end >= start and lab.start <= end]

    fig, (before, after) = plt.subplots(
        2,
        1,
        figsize=(12, 6.4),
        sharex=True,
        gridspec_kw={"hspace": 0.42},
    )
    try:
        fig.patch.set_facecolor(BG)

        _style(before, "BEFORE", f"raw {CHANNEL}, {start:g}–{end:g} s", "#b8c6dd")
        before.plot(times, signal, color=MUTED, linewidth=1.1)
        before.set_ylabel("µV", color=MUTED, fontsize=9)

        _style(after, "AFTER", f"same samples with NiX labels ({CHANNEL})", TEXT)
        after.plot(times, signal, color=TEXT, linewidth=1.1, alpha=0.85)
        after.set_ylabel("µV", color=MUTED, fontsize=9)

        handles: dict[str, Patch] = {}
        for lab in visible:
            color = FAMILY_COLORS[lab.family]
            after.axvspan(lab.start, lab.end, color=color, alpha=0.22, linewidth=0)
            after.axvline(lab.start, color=color, linewidth=1.0, linestyle=(0, (3, 3)))
            after.annotate(
                f"{lab.family}/{lab.kind}\nconf {lab.confidence:.2f}",
                xy=(lab.start, 0.98),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                color=color,
                fontsize=8,
                va="top",
                fontweight="bold",
            )
            handles.setdefault(lab.family, Patch(color=color, alpha=0.5, label=lab.family))

        after.legend(
            handles=list(handles.values()),
            loc="lower right",
            frameon=False,
            labelcolor=TEXT,
            fontsize=9,
            ncols=len(handles) or 1,
        )
        after.set_xlabel("time (s)", color=MUTED, fontsize=9)
        after.set_xlim(start, end)

        for axis in (before, after):
            axis.margins(x=0)

        fig.text(
            0.01,
            0.015,
            "Real data: PhysioNet EEG Motor Movement/Imagery S001R01 (subject 1, eyes open), "
            "64 ch, 160 Hz. Labels are rule-based detections, not annotations or benchmarks. "
            "The signal is not modified.",
            color=MUTED,
            fontsize=7.5,
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, facecolor=BG, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output


if __name__ == "__main__":
    print(f"wrote {render()}")
