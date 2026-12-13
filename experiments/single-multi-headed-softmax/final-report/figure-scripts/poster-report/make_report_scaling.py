"""Report Figs 2 and 3: ICL onset against input dimension (N = 40) and against context length (d = 20), with the
fitted SGD theory curves, in the report's style (the team's make_scaling_onset.py: two 4.1 x 2.3 in panels).

  python make_report_scaling.py <exported sweep json> <output folder>

Data: the 2026-12-07 sweep exported by export_scaling_data.py (--anchor 20,40 --min-seeds 1): kappa = 1, batch 64,
one seed, every run 72,000 updates; onset is the relative onset (first of two evaluations at or above half the run's
final learned fraction), in updates. SGD fits, one amplitude each in log space over the SGD points with N >= d (where the analysis applies; the curve is
drawn over the whole range, so points with N < d show how far they fall from it):
m* = A sqrt(d) (dimension) and m* = A / kappa_N with kappa_N = (N / (N + 1))^2 (context length).
Colours as in the report: SGD #440154, Adam #31688e, Muon #35b779.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SERIES = {"adam": ("Adam", "#31688e", "s"), "muon": ("Muon", "#35b779", "^"), "sgd": ("SGD", "#440154", "o")}
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "xtick.color": "#555555", "ytick.color": "#555555"})
sc = json.loads(SRC.read_text())
B, anchor = sc["batch_size"], sc["anchor"]
fits = {}


def panel(axis):
    if axis == "d":
        xlabel, title, stem = r"input dimension $d$", rf"$N = {anchor['N']}$", "scaling_dim_onset"
        shape, fit_label = np.sqrt, r"SGD fit: $m^*=A\sqrt{d}$"
    else:
        xlabel, title, stem = r"training context length $N$", rf"$d = {anchor['d']}$", "scaling_context_onset"
        shape, fit_label = (lambda n: ((n + 1) / n) ** 2), r"SGD fit: $m^*=A/\kappa_N$"
    fig, ax = plt.subplots(figsize=(4.10, 2.32))
    fig.subplots_adjust(left=.16, right=.97, bottom=.20, top=.77)
    handles = []
    ticks = sorted({p[axis] for p in sc["points"] if p["axis"] == axis})
    for opt, (label, colour, marker) in SERIES.items():
        pts = sorted((p[axis], p["median"] / B) for p in sc["points"]
                     if p["axis"] == axis and p["optimizer"] == opt and p["median"] is not None)
        xs, ys = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
        h, = ax.plot(xs, ys, marker=marker, ls="-", lw=.9, ms=4.2, color=colour, label=label, zorder=3)
        handles.append(h)
        if opt == "sgd":
            use = xs <= anchor["N"] if axis == "d" else xs >= anchor["d"]      # N >= d only
            amplitude = np.exp(np.mean(np.log(ys[use]) - np.log(shape(xs[use]))))
            grid = np.geomspace(xs.min(), xs.max(), 200)
            f, = ax.plot(grid, amplitude * shape(grid), color=colour, lw=.7, ls=(0, (4, 3)), label=fit_label, zorder=1)
            handles.append(f)
            fits[axis] = dict(amplitude=float(amplitude),
                              ratio_measured_to_fit={int(x): round(float(y / (amplitude * shape(x))), 2) for x, y in zip(xs, ys)})
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.17, ticks[-1] * 1.17)
    low = min(p["median"] / B for p in sc["points"] if p["median"] is not None and p["axis"] == axis)
    high = max(p["median"] / B for p in sc["points"] if p["median"] is not None and p["axis"] == axis)
    y_ticks = [t for t in (30, 100, 300, 1000, 3000, 10000, 30000, 100000) if low / 1.6 <= t <= high * 1.6]
    ax.set_ylim(low / 1.6, high * 1.6)
    ax.set_yticks(y_ticks, labels=[f"{t:,}" for t in y_ticks])
    ax.set_title(title, loc="left", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Onset $m^*$ (updates)")
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.6,
               handletextpad=.4, columnspacing=.9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


panel("d")
panel("N")
print(json.dumps(fits, indent=1))
