"""Report Figs 2 and 3 with three seeds, in the report's own style, plus the shared-threshold figure (2026-12-12).

    python -I make_report_scaling_3seeds.py <results/analysis/sweep_points.json> <output folder>

Style and fits are those of tmp/poster-20261206/report/make_report_scaling.py, which drew the one-seed Figs 2 and 3
(4.1 x 2.3 in panels, serif 7.5 pt, colours SGD #440154 / Adam #31688e / Muon #35b779, y ticks 30, 100, 300, ...).
Changes: the data are the three-seed medians of the 2026-12-11 sweep (seeds 10-12, settings tuned at d = 20, onsets in
updates, from scripts/analyze.py sweeps), and bars show the range over the seeds. SGD fits as before: one amplitude in
log space over the SGD medians with N >= d (d <= 40 for the dimension sweep, N >= 20 for the context sweep).
The third figure (appendix) shows the updates to a learned fraction of 0.2 and the final learned fraction.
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
ANCHOR = {"d": 20, "N": 40}            # the context sweep's d, the dimension sweep's N
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42})
points = [p for p in json.loads(SRC.read_text())["points"] if p["lr"] == ORIGINAL[p["opt"]]]
fits = {}


def series(axis, opt, key):
    rows = []
    for p in points:
        if p["axis"] != axis or p["opt"] != opt:
            continue
        s = p["relative"] if key == "relative" else p["level"] if key == "level" else p["absolute"][key]
        if s["median"] is not None:
            rows.append((p[axis], s["median"], s["low"], s["high"]))
    rows.sort()
    return [np.array(c, float) for c in zip(*rows)]


def log_ticks(ax, low, high):
    ax.set_yscale("log")
    ticks = [t for t in (30, 100, 300, 1000, 3000, 10000, 30000, 100000) if low / 1.6 <= t <= high * 1.6]
    ax.set_ylim(low / 1.6, high * 1.6)
    ax.set_yticks(ticks, labels=[f"{t:,}" for t in ticks])


def x_axis(ax, axis):
    ticks = sorted({p[axis] for p in points if p["axis"] == axis})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.17, ticks[-1] * 1.17)
    ax.set_xlabel(r"input dimension $d$" if axis == "d" else r"training context length $N$")


def draw(ax, axis, key, fit):
    handles, lows, highs = [], [], []
    for opt, (label, colour, marker) in SERIES.items():
        xs, med, lo, hi = series(axis, opt, key)
        h = ax.errorbar(xs, med, yerr=[med - lo, hi - med], marker=marker, ls="-", lw=.9, ms=4.2, capsize=2,
                        elinewidth=.8, color=colour, label=label, zorder=3)
        handles.append(h)
        lows.append(lo.min()), highs.append(hi.max())
        if fit and opt == "sgd":
            shape = np.sqrt if axis == "d" else (lambda n: ((n + 1) / n) ** 2)
            use = xs <= ANCHOR["N"] if axis == "d" else xs >= ANCHOR["d"]        # N >= d only
            amplitude = np.exp(np.mean(np.log(med[use]) - np.log(shape(xs[use]))))
            grid = np.geomspace(xs.min(), xs.max(), 200)
            f, = ax.plot(grid, amplitude * shape(grid), color=colour, lw=.7, ls=(0, (4, 3)),
                         label=r"SGD fit: $m^*=A\sqrt{d}$" if axis == "d" else r"SGD fit: $m^*=A/\kappa_N$", zorder=1)
            handles.append(f)
            fits[axis] = dict(amplitude=float(amplitude), fitted_on=[int(x) for x in xs[use]],
                              ratio_measured_to_fit={int(x): round(float(y / (amplitude * shape(x))), 3)
                                                     for x, y in zip(xs, med)})
    x_axis(ax, axis)
    return handles, min(lows), max(highs)


for axis, stem in (("d", "scaling_dim_onset_3seeds"), ("N", "scaling_context_onset_3seeds")):
    fig, ax = plt.subplots(figsize=(4.10, 2.32))
    fig.subplots_adjust(left=.16, right=.97, bottom=.20, top=.77)
    handles, low, high = draw(ax, axis, "relative", fit=True)
    log_ticks(ax, low, high)
    ax.set_title(rf"$N = {ANCHOR['N']}$" if axis == "d" else rf"$d = {ANCHOR['d']}$", loc="left", fontsize=8)
    ax.set_ylabel(r"Onset $m^*$ (updates)")
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.6,
               handletextpad=.4, columnspacing=.9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300)
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.2))
for col, axis in enumerate(("d", "N")):
    _, low, high = draw(axes[0, col], axis, "0.2", fit=False)
    log_ticks(axes[0, col], low, high)
    draw(axes[1, col], axis, "level", fit=False)
    axes[0, col].set_title(rf"$N = {ANCHOR['N']}$" if axis == "d" else rf"$d = {ANCHOR['d']}$", loc="left", fontsize=8)
axes[0, 0].set_ylabel(r"updates to LF $\geq$ 0.2")
axes[1, 0].set_ylabel("final learned fraction")
proxies = [Line2D([], [], color=c, marker=m, ms=4, lw=.9, label=l) for l, c, m in SERIES.values()]
fig.legend(handles=proxies, loc="upper center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, .94))
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"scaling_shared_threshold_and_level.{ext}", dpi=300)
plt.close(fig)
print(json.dumps(fits, indent=1))
