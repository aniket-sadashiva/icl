"""Poster scaling figure for a sweep exported by export_scaling_data.py (any batch size and anchor): updates to ICL
onset against input dimension d and against context length N, in the poster figures' style (7.6 in wide, 15 pt).
Made for the 2026-12-07 GPU sweep anchored at the tuning point (d sweep at N = 40, N sweep at d = 20, one seed).

  python make_scaling_anchor_figure.py <exported json> <output stem> [--png] [--plain] [--extra <exported json> <label>]

--plain draws every marker filled (the poster's Fig 6, whose caption has no room to explain hollow markers).

--extra adds points from a second export (e.g. a run trained longer): each is joined to its optimizer's line and
labelled, so it is not mistaken for a standard-length run (the user, 2026-12-07: "just connect it normally": a solid
link and a filled marker, like the other points).

Onset is the report's relative onset (export_scaling_data.py), converted to updates (prompts / batch size). Points
where the seed(s) never reached onset are left out and listed in a footnote; a point whose late learned fraction is
below 0.2 is drawn hollow (weak learning, so its onset only marks reaching half of a small level). With several
seeds the band is their range. Colours as in the report: SGD #440154, Adam #31688e, Muon #35b779.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, STEM = Path(sys.argv[1]), Path(sys.argv[2])
PNG = "--png" in sys.argv
PLAIN = "--plain" in sys.argv                         # every marker filled (no hollow weak-learning markers)
EXTRA = None
if "--extra" in sys.argv:
    i = sys.argv.index("--extra")
    EXTRA = (json.loads(Path(sys.argv[i + 1]).read_text()), sys.argv[i + 2])
W, WEAK = 7.6, 0.2
COLOUR = {"sgd": "#440154", "adam": "#31688e", "muon": "#35b779"}
MARKER = {"adam": "s", "muon": "^", "sgd": "o"}
NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
ORDER = ("muon", "adam", "sgd")
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "xtick.color": "#555555",
                     "ytick.color": "#555555", "font.family": "serif", "mathtext.fontset": "cm",
                     "lines.linewidth": 2.2})
sc = json.loads(SRC.read_text())
B, anchor = sc["batch_size"], sc["anchor"]
assert not sc["problems"], sc["problems"]
for p in sc["points"]:
    assert p["median"] is None or (p["low"] % B == 0 and p["high"] % B == 0), p
AXES = (("d", f"input dimension $d$ ($N = {anchor['N']}$)"), ("N", f"context length $N$ ($d = {anchor['d']}$)"))
fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
missing, weak_any = [], False
for ax, (axis, label) in zip(axes, AXES):
    for o in reversed(ORDER):
        mine = [p for p in sc["points"] if p["optimizer"] == o and p["axis"] == axis]
        missing += [(o, axis, p[axis]) for p in mine if p["median"] is None]
        pts = sorted((p[axis], p["median"] / B, p["low"] / B, p["high"] / B, p["level"]) for p in mine
                     if p["median"] is not None)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        if any(p[2] != p[3] for p in pts):
            ax.fill_between(xs, [p[2] for p in pts], [p[3] for p in pts], color=COLOUR[o], alpha=.18, lw=0)
        ax.plot(xs, [p[1] for p in pts], color=COLOUR[o], zorder=3, label=NAME[o])
        for x, m, _, _, level in pts:
            weak = level < WEAK and not PLAIN
            weak_any |= weak
            ax.plot(x, m, marker=MARKER[o], ms=6 if weak else 5, color=COLOUR[o], zorder=4,
                    markerfacecolor="white" if weak else COLOUR[o], markeredgewidth=1.6 if weak else 1)
    if EXTRA:                                            # longer-trained points: hollow, dashed link, labelled
        extra, tag = EXTRA
        assert extra["batch_size"] == B
        for q in extra["points"]:
            if q["axis"] != axis or q["median"] is None:
                continue
            o = q["optimizer"]
            base = sorted((p[axis], p["median"] / B) for p in sc["points"]
                          if p["optimizer"] == o and p["axis"] == axis and p["median"] is not None and p[axis] < q[axis])
            y = q["median"] / B
            if base:
                ax.plot([base[-1][0], q[axis]], [base[-1][1], y], color=COLOUR[o], zorder=3)
            ax.plot(q[axis], y, marker=MARKER[o], ms=5, color=COLOUR[o], zorder=4)
            if tag:                                      # an empty label: the caption says it instead
                ax.annotate(tag, (q[axis], y), xytext=(-6, 6), textcoords="offset points", ha="right", va="bottom",
                            fontsize=11, color=COLOUR[o])                # inside the axes: the poster crops the top
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = sorted({p[axis] for p in sc["points"] if p["axis"] == axis})
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=11)
    ax.minorticks_off()
    ax.set_xlabel(label)
axes[0].set_ylabel("updates to onset")
if EXTRA and EXTRA[1]:                                   # headroom so the label sits above the point, inside the axes
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high * 3)
    import math
    axes[0].set_yticks([10.0 ** k for k in range(math.ceil(math.log10(low)), math.floor(math.log10(high * 3)) + 1)])
    axes[0].minorticks_off()
fig.tight_layout(rect=(0, 0, 1, .84), w_pad=.8)
handles = [plt.Line2D([], [], color=COLOUR[o], marker=MARKER[o], ms=5) for o in ORDER]
fig.legend(handles, [NAME[o] for o in ORDER], ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False,
           handlelength=1.8, columnspacing=1.6, borderaxespad=0)
fig.savefig(STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
if PNG:
    fig.savefig(STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
print("wrote", STEM.with_suffix(".pdf"), "| no onset:", missing or "none", "| hollow (weak) points:", weak_any)
