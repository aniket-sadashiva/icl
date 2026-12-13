"""Figs 2 and 3 of the report combined side by side (2026-12-12): one full-width figure with two panels and a shared legend,
drawn at final size (no LaTeX scaling), in the style of make_report_scaling_3seeds.py (same data, fits, colours).

    python -I make_scaling_side_by_side.py <results/analysis/sweep_points.json> <output folder>

Output: scaling_onset_3seeds.pdf, one 5.5 x 2.35 in figure: (a) dimension sweep, (b) context sweep, shared legend.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SERIES = {"adam": ("Adam", "#31688e", "s"), "muon": ("Muon", "#35b779", "^"), "sgd": ("SGD", "#440154", "o")}
ORIGINAL = {"adam": 3e-4, "muon": 0.03, "sgd": 0.01}
ANCHOR = {"d": 20, "N": 40}
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42})
points = [p for p in json.loads(SRC.read_text())["points"] if p["lr"] == ORIGINAL[p["opt"]]]
fits = {}

fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35))
fig.subplots_adjust(left=.095, right=.99, bottom=.18, top=.80, wspace=.32)
for ax, axis, title in ((axes[0], "d", r"(a) $N = 40$"), (axes[1], "N", r"(b) $d = 20$")):
    lows, highs = [], []
    for opt, (label, colour, marker) in SERIES.items():
        rows = sorted((p[axis], p["relative"]["median"], p["relative"]["low"], p["relative"]["high"])
                      for p in points if p["axis"] == axis and p["opt"] == opt and p["relative"]["median"] is not None)
        xs, med, lo, hi = (np.array(c, float) for c in zip(*rows))
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], marker=marker, ls="-", lw=.9, ms=3.8, capsize=1.8,
                    elinewidth=.7, color=colour, zorder=3)
        lows.append(lo.min()), highs.append(hi.max())
        if opt == "sgd":
            shape = np.sqrt if axis == "d" else (lambda n: ((n + 1) / n) ** 2)
            use = xs <= ANCHOR["N"] if axis == "d" else xs >= ANCHOR["d"]
            amp = np.exp(np.mean(np.log(med[use]) - np.log(shape(xs[use]))))
            grid = np.geomspace(xs.min(), xs.max(), 200)
            ax.plot(grid, amp * shape(grid), color=colour, lw=.7, ls=(0, (4, 3)), zorder=1)
            ax.text(grid[-1], amp * shape(grid[-1]) / 1.45, r"$A\sqrt{d}$" if axis == "d" else r"$A/\kappa_N$",
                    color=colour, fontsize=7, ha="right", va="top")
            fits[axis] = {int(x): round(float(y / (amp * shape(x))), 3) for x, y in zip(xs, med)}
    ticks = sorted({p[axis] for p in points if p["axis"] == axis})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.17, ticks[-1] * 1.17)
    ax.set_yscale("log")
    low, high = min(lows), max(highs)
    yt = [t for t in (30, 100, 300, 1000, 3000, 10000, 30000, 100000) if low / 1.6 <= t <= high * 1.6]
    ax.set_ylim(low / 1.6, high * 1.6)
    ax.set_yticks(yt, labels=[f"{t:,}" for t in yt])
    ax.minorticks_off()
    ax.set_xlabel(r"input dimension $d$" if axis == "d" else r"training context length $N$")
    ax.set_title(title, loc="left", fontsize=8)
axes[0].set_ylabel(r"Onset $m^*$ (updates)")
handles = [Line2D([], [], color=c, marker=m, ms=3.8, lw=.9, label=l) for l, c, m in SERIES.values()]
handles.append(Line2D([], [], color=SERIES["sgd"][1], lw=.7, ls=(0, (4, 3)), label="SGD fit"))
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5, handlelength=1.8,
           handletextpad=.4, columnspacing=1.4, bbox_to_anchor=(.5, 1.0))
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"scaling_onset_3seeds.{ext}", dpi=300)
plt.close(fig)
print(json.dumps(fits))
