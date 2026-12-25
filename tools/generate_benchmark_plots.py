#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Benchmark Plot Generator
"""Draw the benchmark figures from the recorded campaign and from a seeded run.

1. ``controller_latency_comparison.png`` — P50/P95/P99 of each controller, read
   from the stress-test report. The tool never writes that report.
2. ``turbulence_suppression.png`` — field and energy of a seeded run.

The surrogate plant of the campaign does not take coil currents, so no figure shows
a controlled trajectory. A figure without data is not drawn: the tool names the reason and ends with
status 1. A figure whose drawing did not change keeps the year it carries.

Usage::

    python tools/generate_benchmark_plots.py
    python tools/generate_benchmark_plots.py --quick --output-dir build/figures
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from scpn_fusion.core.fno_turbulence_suppressor import CONTROL_START, simulate_suppression

# Dark theme matching repo aesthetic
DARK_BG = "#00050a"
DARK_FG = "#e0e8f0"
GRID_COLOR = "#1a2a3a"
ACCENT_COLORS = ["#00ccff", "#ff6644", "#44ff88", "#ffaa22"]

FIG_W, FIG_H = 12.8, 6.4
DPI = 150
PERCENTILES = ("p50", "p95", "p99")


# House PNG metadata of each figure: no tool name; ``Software: None`` drops the entry
# matplotlib would add.
_FIGURE_TEXT: dict[str, tuple[str, str]] = {
    "controller_latency_comparison": (
        "SCPN-FUSION-CORE — controller latency comparison",
        "P50/P95/P99 controller latency bar chart from the stress-test campaign report.",
    ),
    "turbulence_suppression": (
        "SCPN-FUSION-CORE — turbulence suppression",
        "Turbulence field and energy of one seeded run with the suppression loop.",
    ),
}


class MissingData(Exception):
    """A figure cannot be drawn from what is recorded."""


def _figure_metadata(key: str, year: int) -> dict[str, str | None]:
    """Return the house PNG metadata of figure ``key``, in the house order."""
    title, description = _FIGURE_TEXT[key]
    return {
        "Title": title,
        "Author": "Miroslav Šotek, ANULUM",
        "Description": description,
        "Copyright": (
            f"1996-{year} Miroslav Šotek <protoscience@anulum.li>; 2020-{year} Miroslav Šotek "
            "<protoscience@anulum.li>. Licence AGPL-3.0-or-later; commercial licensing: "
            "protoscience@anulum.li."
        ),
        "Comment": (
            "SCPN Reactor Systems figure. Repository: https://github.com/anulum/scpn-fusion-core"
        ),
        "Software": None,
    }


def _png(fig: Figure, key: str, year: int) -> bytes:
    """Return the PNG file of a figure that was last changed in ``year``."""
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        dpi=DPI,
        facecolor=DARK_BG,
        bbox_inches="tight",
        metadata=_figure_metadata(key, year),
    )
    return buffer.getvalue()


def write_figure(fig: Figure, output: Path, today: date) -> bool:
    """Write a figure when its drawing changed and say whether it did."""
    key = output.stem
    if output.is_file():
        present = output.read_bytes()
        carried = re.search(rb"1996-(\d{4}) Miroslav", present)
        if carried and _png(fig, key, int(carried[1])) == present:
            return False
    output.write_bytes(_png(fig, key, today.year))
    return True


def _apply_dark_theme(fig: Figure, axes: Sequence[Axes]) -> None:
    """Apply dark theme to figure and axes."""
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=DARK_FG, which="both")
        ax.xaxis.label.set_color(DARK_FG)
        ax.yaxis.label.set_color(DARK_FG)
        ax.title.set_color(DARK_FG)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(True, color=GRID_COLOR, alpha=0.5, linestyle="--", linewidth=0.5)


def _legend(ax: Axes) -> None:
    """Add the legend in the colours of the theme."""
    ax.legend(fontsize=10, facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=DARK_FG)


def read_latencies(report: Path) -> dict[str, tuple[int, list[float]]]:
    """Return episodes and latency percentiles in microseconds of each measured controller."""
    if not report.is_file():
        raise MissingData(f"no campaign report at {report}")
    data = json.loads(report.read_text(encoding="utf-8"))
    controllers = data.get("controllers") if isinstance(data, dict) else None
    if not isinstance(controllers, dict):
        raise MissingData(f"{report.name} has no controllers")
    measured: dict[str, tuple[int, list[float]]] = {}
    for name, metrics in controllers.items():
        values = [metrics.get(f"{p}_control_policy_latency_us") for p in PERCENTILES]
        if all(type(value) in (int, float) and value > 0 for value in values):
            measured[name] = (int(metrics["n_episodes"]), [float(value) for value in values])
    if not measured:
        raise MissingData(f"{report.name} has no measured latency")
    return measured


def latency_figure(report: Path) -> Figure:
    """Draw the P50/P95/P99 latency of each controller of the report."""
    measured = read_latencies(report)
    episodes = sorted({count for count, _ in measured.values()})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    _apply_dark_theme(fig, [ax])
    x = np.arange(len(measured))
    width = 0.25
    colours = (ACCENT_COLORS[0], ACCENT_COLORS[1], ACCENT_COLORS[3])
    for index, (percentile, colour) in enumerate(zip(PERCENTILES, colours, strict=True)):
        heights = [values[index] for _, values in measured.values()]
        bars = ax.bar(
            x + (index - 1) * width, heights, width, label=percentile.upper(), color=colour
        )
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=DARK_FG, fontweight="bold", padding=2)
    ax.set_yscale("log")
    ax.set_ylabel("Latency of one control step (µs)", fontsize=13, fontweight="bold")
    ax.set_title(
        "Controller latency in the stress-test report, episodes per controller: "
        + ", ".join(map(str, episodes)),
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(list(measured), fontsize=12)
    _legend(ax)
    fig.tight_layout()
    return fig


def suppression_figure(steps: int) -> Figure:
    """Draw the last field and the energy of a seeded turbulence run."""
    run = simulate_suppression(steps)
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), width_ratios=[1.2, 1])
    _apply_dark_theme(fig, [left, right])
    left.grid(False)
    image = left.imshow(run.field, cmap="inferno", aspect="auto")
    left.set_title(f"Turbulence field after {steps} steps", fontsize=13, fontweight="bold")
    left.set_xlabel("Grid index x", fontsize=11)
    left.set_ylabel("Grid index y", fontsize=11)
    bar = fig.colorbar(image, ax=left, fraction=0.046, pad=0.04)
    bar.ax.tick_params(colors=DARK_FG)
    right.plot(run.energy, color=ACCENT_COLORS[0], linewidth=2, label="Mean square of the field")
    right.axvline(CONTROL_START, color=ACCENT_COLORS[1], linestyle="--", label="Suppression starts")
    right.set_title(f"Energy, controller {run.backend}", fontsize=13, fontweight="bold")
    right.set_xlabel("Time step", fontsize=11)
    right.set_ylabel("Energy (a.u.)", fontsize=11)
    _legend(right)
    fig.tight_layout()
    return fig


def main(argv: Sequence[str] | None = None, today: date | None = None) -> int:
    """Draw every figure whose data exist; return 1 when one is missing."""
    parser = argparse.ArgumentParser(description="Draw the benchmark figures")
    parser.add_argument("--quick", action="store_true", help="Use a shorter run")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts" / "figures")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "validation" / "reports" / "stress_test_campaign.json",
        help="Report of the controller stress test",
    )
    args = parser.parse_args(argv)
    day = today if today is not None else datetime.now(UTC).date()
    figures: dict[str, Callable[[], Figure]] = {
        "controller_latency_comparison": lambda: latency_figure(args.report),
        "turbulence_suppression": lambda: suppression_figure(80 if args.quick else 200),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for name, draw in figures.items():
        try:
            fig = draw()
        except MissingData as reason:
            print(f"{name}: not drawn, {reason}", file=sys.stderr)
            status = 1
            continue
        written = write_figure(fig, args.output_dir / f"{name}.png", day)
        plt.close(fig)
        print(f"{name}: {'written' if written else 'unchanged'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
