"""Dimension and context-length scaling of ICL onset at larger batch sizes (one-layer softmax model, kappa = 1).
The user, 2026-12-06: "optimized scaling plots for our single layer architecture for batch size 512 and 256".

  python make_batch_scaling_figures.py <data folder> <figures folder> <batch sizes, e.g. 256,512> [--png]

Data: <data folder>/scaling_b<B>.json, written by code_for_checks/poster/export_scaling_data.py from the
batch_scaling.py sweeps (seeds 10-12, the batch grid's 13 (d, N) points, 1,536,000 prompts per run). Every optimizer
uses its bracketed kappa = 1 setting for that batch size (tuned at d = 20, N = 40). Onset is the report's relative
onset (first of two evaluations at or above half the run's late level; level < 0.05 = did not learn); a point is
drawn when at least two of its three seeds learned, as the median with the seeds' range as a band; a seed whose
training diverged counts as not learned; a point whose median late learned fraction is below 0.2 is drawn hollow
(weak learning: its onset only marks reaching half of a small level). A footnote lists all three cases.
Units: all three optimizers share the batch size in a figure, so onset is in updates (as in the report).
The figures share their y range, so batch sizes can be compared by eye; the same look as the poster's batch-64
figure (figures/poster/poster_scaling_b64.pdf). Colours: SGD #440154, Adam #31688e, Muon #35b779.
Output: scaling_b<B>.pdf for each batch size (and PNGs with --png).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BATCHES = [int(b) for b in sys.argv[3].split(",")]
PNG = "--png" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
W = 7.6
COLOUR = {"sgd": "#440154", "adam": "#31688e", "muon": "#35b779"}
MARKER = {"adam": "s", "muon": "^", "sgd": "o"}
NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
ORDER = ("muon", "adam", "sgd")
AXES = (("d", "input dimension $d$ ($N = 31$)"), ("N", "context length $N$ ($d = 8$)"))
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "xtick.color": "#555555",
                     "ytick.color": "#555555", "font.family": "serif", "mathtext.fontset": "cm",
                     "lines.linewidth": 2.2})

data = {}
for b in BATCHES:
    sc = json.loads((DATA / f"scaling_b{b}.json").read_text())
    assert sc["batch_size"] == b and all(r["batch_size"] == b for r in sc["runs"]), b
    assert not sc["problems"], (b, sc["problems"])
    for p in sc["points"]:                                   # onsets are exported in prompts: whole updates
        assert p["median"] is None or (p["low"] % b == 0 and p["high"] % b == 0), p
    data[b] = sc
values = [v / b for b, sc in data.items() for p in sc["points"] if p["median"] is not None
          for v in (p["low"], p["high"])]
YLIM = (min(values) / 1.6, max(values) * 1.6)              # one y range for every batch size
WEAK = 0.2                                                 # late learned fraction below this: weak learning

for b, sc in data.items():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True)
    missing = {}                                             # (axis, value) -> optimizers that never reached onset
    weak_points = 0
    for ax, (axis, label) in zip(axes, AXES):
        for o in reversed(ORDER):
            mine = [p for p in sc["points"] if p["optimizer"] == o and p["axis"] == axis]
            for p in mine:
                if p["median"] is None:
                    missing.setdefault((axis, p[axis]), []).append(o)
            pts = sorted((p[axis], p["median"] / b, p["low"] / b, p["high"] / b, p["level"]) for p in mine
                         if p["median"] is not None)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ax.fill_between(xs, [p[2] for p in pts], [p[3] for p in pts], color=COLOUR[o], alpha=.18, lw=0)
            ax.plot(xs, [p[1] for p in pts], color=COLOUR[o], label=NAME[o], zorder=3)
            for x, m, _, _, level in pts:                    # hollow: learns only weakly, so its onset is soft
                weak = level < WEAK
                weak_points += weak
                ax.plot(x, m, marker=MARKER[o], ms=6 if weak else 5, color=COLOUR[o], zorder=4,
                        markerfacecolor="white" if weak else COLOUR[o], markeredgewidth=1.6 if weak else 1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(*YLIM)
        ticks = sorted({p[axis] for p in sc["points"] if p["axis"] == axis})
        if axis == "N":
            ticks = [t for t in ticks if t in (3, 7, 17, 31, 63, 127)]      # 11 and 47 would crowd the axis
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=11)
        ax.minorticks_off()
        ax.set_xlabel(label)
    axes[0].set_ylabel("updates to onset")
    fig.tight_layout(rect=(0, 0, 1, .84), w_pad=.8)
    notes = []                                               # a footnote under the panels
    if missing:                                              # points left out: most seeds never reached onset
        parts = []
        for (axis, value), opts in sorted(missing.items(), key=lambda kv: ([a for a, _ in AXES].index(kv[0][0]), kv[0][1])):
            who = "every optimizer" if len(opts) == len(ORDER) else " and ".join(NAME[o] for o in sorted(opts, key=ORDER.index))
            parts.append(f"{who} at ${axis} = {value}$")
        notes.append("No onset (most seeds): " + "; ".join(parts) + ".")
    for p in sc["points"]:                                   # seeds whose training loss blew up (count as no onset)
        if p.get("diverged"):
            notes.append(f"{NAME[p['optimizer']]} diverged in {p['diverged']} of {p['seeds']} seeds at "
                         f"${p['axis']} = {p[p['axis']]}$ (counted as no onset).")
    if weak_points:
        notes.append(f"Hollow markers: weak learning (late learned fraction below {WEAK}), so the onset is soft.")
    if notes:
        fig.text(.01, -.01, "\n".join(notes), fontsize=10.5, color="#555555", ha="left", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = sorted(range(len(labels)), key=lambda i: [NAME[o] for o in ORDER].index(labels[i]))
    key = {NAME[o]: o for o in ORDER}                        # legend entries with each optimizer's marker
    handles = [plt.Line2D([], [], color=COLOUR[key[l]], marker=MARKER[key[l]], ms=5) for l in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=len(order), loc="upper left",
               bbox_to_anchor=(.33, 1.0), frameon=False, handlelength=1.8, columnspacing=1.6, borderaxespad=0)
    fig.text(.01, .985, f"batch {b}, $\\kappa = 1$", fontsize=15, ha="left", va="top")
    fig.savefig(OUT / f"scaling_b{b}.pdf", bbox_inches="tight", pad_inches=0.04)
    if PNG:
        fig.savefig(OUT / f"scaling_b{b}.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
print("wrote", ", ".join(f"scaling_b{b}.pdf" for b in BATCHES), f"(y range {YLIM[0]:.0f}-{YLIM[1]:.0f} updates)")
