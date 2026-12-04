#!/usr/bin/env python3
"""Create the paper-ready DensePol angle-count convergence figure."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DEFAULT = Path("outputs/angular")
COUNTS = [4, 8, 16, 32, 90, 180]


def to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def metric_rows(
    rows: list[dict[str, str]],
    scope: str,
    metric: str,
) -> dict[int, dict[str, str]]:
    return {
        int(row["n_angles"]): row
        for row in rows
        if row["scope"] == scope and row["metric"] == metric
    }


def plot_curve(
    axis: plt.Axes,
    rows: dict[int, dict[str, str]],
    counts: list[int],
    label: str,
    color: str,
    linestyle: str,
    marker: str,
    hollow_reference: bool = False,
) -> None:
    available = [count for count in counts if count in rows]
    connected = [count for count in available if not (hollow_reference and count == 180)]
    x = np.asarray([counts.index(count) for count in connected], dtype=np.float64)
    y = np.asarray([to_float(rows[count]["capture_mean"]) for count in connected])
    low = np.asarray([to_float(rows[count]["ci95_low"]) for count in connected])
    high = np.asarray([to_float(rows[count]["ci95_high"]) for count in connected])
    lower_error = np.where(np.isfinite(low), np.maximum(y - low, 0.0), 0.0)
    upper_error = np.where(np.isfinite(high), np.maximum(high - y, 0.0), 0.0)
    phase_low = np.asarray([to_float(rows[count]["mean_phase_p05"]) for count in connected])
    phase_high = np.asarray([to_float(rows[count]["mean_phase_p95"]) for count in connected])
    if np.any(np.isfinite(phase_low)) and np.any(np.isfinite(phase_high)):
        axis.fill_between(x, phase_low, phase_high, color=color, alpha=0.10, linewidth=0)
    axis.errorbar(
        x,
        y,
        yerr=np.vstack([lower_error, upper_error]),
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markersize=5.5,
        linewidth=1.8,
        capsize=2.5,
        markerfacecolor=color,
        markeredgewidth=1.4,
    )
    if hollow_reference and 180 in rows:
        reference_x = counts.index(180)
        reference_y = to_float(rows[180]["capture_mean"])
        axis.plot(
            [reference_x],
            [reference_y],
            marker=marker,
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.5,
            linestyle="none",
            zorder=5,
        )


def style_axis(axis: plt.Axes, ylabel: str) -> None:
    axis.set_xticks(range(len(COUNTS)), [str(count) for count in COUNTS])
    axis.set_xlabel("Number of analyzer angles")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DEFAULT)
    parser.add_argument("--scope", choices=("combined", "run", "dome"), default="combined")
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    rows = read_rows(args.results / "summary.csv")
    diagnostics = read_rows(args.results / "diagnostic_summary.csv")

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "figure.dpi": args.dpi,
            "savefig.dpi": args.dpi,
            "font.family": "DejaVu Sans",
            # Embed scalable TrueType outlines in PDF instead of Type-3 glyphs;
            # conference PDF validators reject the latter.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {"convergence": "#2166ac", "disjoint": "#b2182b", "heldout": "#1b7837"}
    figure, axes = plt.subplots(2, 2, figsize=(7.15, 4.75), constrained_layout=True)

    panels = [
        ("qu_l2_mean", r"$\sqrt{\Delta q^2+\Delta u^2}$", "(a) Normalized Stokes"),
        ("dolp_mae_mean", "Absolute DoLP deviation", "(b) DoLP"),
        ("aolp_mae_deg_mean", "Circular AoLP deviation (deg.)", "(c) AoLP"),
    ]
    for panel_index, (axis, (suffix, ylabel, title)) in enumerate(zip(axes.flat[:3], panels)):
        convergence = metric_rows(rows, args.scope, f"conv_{suffix}")
        disjoint = metric_rows(rows, args.scope, f"disjoint_{suffix}")
        plot_curve(
            axis,
            convergence,
            COUNTS,
            "to 180-view internal reference",
            colors["convergence"],
            "-",
            "o",
            hollow_reference=True,
        )
        plot_curve(
            axis,
            disjoint,
            COUNTS,
            "disjoint N-view fits",
            colors["disjoint"],
            "--",
            "s",
        )
        style_axis(axis, ylabel)
        axis.set_title(title, loc="left", fontweight="bold")
        if panel_index == 0:
            axis.legend(frameon=False)

    heldout_axis = axes.flat[3]
    heldout = metric_rows(rows, args.scope, "heldout_nrmse_mean")
    plot_curve(
        heldout_axis,
        heldout,
        COUNTS,
        "held-out angular prediction",
        colors["heldout"],
        "-",
        "o",
    )
    loo_row = next(
        (
            row
            for row in diagnostics
            if row["scope"] == args.scope and row["metric"] == "loo179_nrmse_mean"
        ),
        None,
    )
    if loo_row is not None:
        y = to_float(loo_row["capture_mean"])
        low = to_float(loo_row["ci95_low"])
        high = to_float(loo_row["ci95_high"])
        heldout_axis.errorbar(
            [COUNTS.index(180)],
            [y],
            yerr=[[max(y - low, 0.0)], [max(high - y, 0.0)]],
            color="#762a83",
            marker="D",
            markerfacecolor="white",
            markeredgewidth=1.4,
            linestyle="none",
            capsize=2.5,
            label="179-view leave-one-out reference",
        )
    style_axis(heldout_axis, "Held-out intensity nRMSE")
    heldout_axis.set_title("(d) Held-out prediction", loc="left", fontweight="bold")
    labels = [str(count) for count in COUNTS]
    labels[-1] = "179\nLOO"
    heldout_axis.set_xticks(range(len(COUNTS)), labels)
    heldout_axis.legend(frameon=False)

    output_stem = args.results / f"angle_count_convergence_{args.scope}"
    figure.savefig(output_stem.with_suffix(".png"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {output_stem.with_suffix('.png')} and {output_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
