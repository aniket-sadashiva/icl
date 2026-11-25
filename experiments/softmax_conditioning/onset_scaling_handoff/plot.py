"""Regenerate the two onset figures from onset_runs.csv; no training needed."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
COLORS = {"adam": "#D55E00", "muon": "#009E73", "sgd": "#0072B2"}
OPTIMIZERS = ("adam", "muon", "sgd")
DIMENSIONS = (4, 8, 16, 32, 64, 128)
CONTEXTS = (3, 7, 11, 17, 31, 47, 63, 127)


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 10, "axes.linewidth": .8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
    })


def clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False, which="both")


def read_rows() -> list[dict]:
    with (HERE / "onset_runs.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 234:
        raise ValueError(f"Expected 234 per-seed rows, got {len(rows)}")
    return rows


def observed(rows: list[dict], optimizer: str, d: int, n: int) -> list[int]:
    batch = 512 if optimizer == "sgd" else 128
    cell = [row for row in rows
            if row["optimizer"] == optimizer and int(row["batch_size"]) == batch
            and int(row["d"]) == d and int(row["N"]) == n]
    if len(cell) != 3:
        raise ValueError(f"Expected three seeds for {(optimizer, batch, d, n)}")
    return sorted(int(row["relative_onset_updates"]) for row in cell
                  if row["relative_onset_updates"])


def scatter_cell(ax, x: int, onsets: list[int], color: str) -> float | None:
    """Plot a median and min-to-max whisker when two or more seeds reached onset."""
    if len(onsets) < 2:
        return None
    middle = float(median(onsets))
    ax.errorbar(x, middle, yerr=np.array([[middle-onsets[0]], [onsets[-1]-middle]]),
                fmt="o", linestyle="none", ms=4.5, color=color,
                capsize=2.2, elinewidth=.9, zorder=3)
    return middle


def optimizer_handles() -> list[Line2D]:
    return [Line2D([], [], color=COLORS[opt], marker="o", linestyle="none",
                   ms=4.5, label=("SGD (batch 512)" if opt == "sgd" else opt.upper()))
            for opt in OPTIMIZERS]


def plot_dimension(rows: list[dict]) -> dict:
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    sgd_x, sgd_y = [], []
    for opt in OPTIMIZERS:
        for d in DIMENSIONS:
            value = scatter_cell(ax, d, observed(rows, opt, d, 31), COLORS[opt])
            if opt == "sgd" and value is not None:
                sgd_x.append(d)
                sgd_y.append(value)
    x = np.asarray(sgd_x, dtype=float)
    y = np.asarray(sgd_y, dtype=float)
    amplitude = float(np.exp(np.mean(np.log(y) - .5 * np.log(x))))
    line_x = np.geomspace(x.min(), x.max(), 100)
    ax.plot(line_x, amplitude * np.sqrt(line_x), color="0.2", lw=1.3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(DIMENSIONS, [str(d) for d in DIMENSIONS])
    ax.set_xlim(3.4, 150)
    ax.set_ylim(50, 10000)
    ax.set_xlabel("Input dimension d (training N=31)")
    ax.set_ylabel("Onset m* (updates)")
    clean_axes(ax)
    handles = optimizer_handles() + [Line2D([], [], color="0.2", lw=1.3,
        label=r"Predicted SGD fit: $m^*=A\sqrt{d}$")]
    ax.legend(handles=handles, frameon=False, loc="upper left", ncol=1)
    fig.savefig(HERE / "dimension_onset.png", dpi=300)
    plt.close(fig)
    return {"form": "A*sqrt(d)", "amplitude": amplitude,
            "sgd_batch_size": 512, "fit_dimensions": sgd_x,
            "observed_median_updates": dict(zip(map(str, sgd_x), sgd_y))}


def plot_context(rows: list[dict]) -> dict:
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    sgd_x, sgd_y = [], []
    for opt in OPTIMIZERS:
        for n in CONTEXTS:
            value = scatter_cell(ax, n, observed(rows, opt, 8, n), COLORS[opt])
            if opt == "sgd" and value is not None:
                sgd_x.append(n)
                sgd_y.append(value)
    n = np.asarray(sgd_x, dtype=float)
    y = np.asarray(sgd_y, dtype=float)
    kappa = (n / (n + 1)) ** 2
    amplitude = float(np.exp(np.mean(np.log(y) + np.log(kappa))))
    line_n = np.geomspace(n.min(), n.max(), 150)
    ax.plot(line_n, amplitude / (line_n / (line_n + 1)) ** 2,
            color="0.15", lw=1.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(CONTEXTS, [str(n) for n in CONTEXTS])
    ax.set_xlim(2.5, 150)
    ax.set_ylim(50, 5000)
    ax.set_xlabel("Training context N (input dimension d=8)")
    ax.set_ylabel("Onset m* (updates)")
    clean_axes(ax)
    optimizer_legend = ax.legend(handles=optimizer_handles(), frameon=False,
                                 loc="upper right", ncol=1)
    ax.add_artist(optimizer_legend)
    ax.legend(handles=[Line2D([], [], color="0.15", lw=1.5,
              label=r"Predicted SGD fit: $m^*=A/\kappa_N$")], frameon=False,
              loc="center left", bbox_to_anchor=(.03, .49))
    fig.savefig(HERE / "context_onset.png", dpi=300)
    plt.close(fig)
    predicted = amplitude / kappa
    return {"form": "A/kappa_N", "kappa_N": "(N/(N+1))**2",
            "amplitude": amplitude, "sgd_batch_size": 512,
            "fit_contexts": sgd_x,
            "observed_median_updates": dict(zip(map(str, sgd_x), sgd_y)),
            "mean_absolute_relative_error": float(np.mean(np.abs(predicted/y-1))),
            "log_rmse": float(np.sqrt(np.mean(np.log(predicted/y)**2)))}


def main() -> None:
    style()
    rows = read_rows()
    fits = {"dimension": plot_dimension(rows), "context": plot_context(rows)}
    (HERE / "fit_summary.json").write_text(json.dumps(fits, indent=2) + "\n")
    print(f"Wrote both PNGs and fit_summary.json to {HERE}")


if __name__ == "__main__":
    main()
