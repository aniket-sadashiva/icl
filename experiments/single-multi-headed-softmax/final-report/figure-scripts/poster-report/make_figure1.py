"""Figure 1 of the report: (a) the in-context regression task and ICL onset at kappa = 10 for SGD, Adam and Muon;
(b) the one-layer multi-head softmax model.

  python make_figure1.py <matched_batch_data.json> <output folder>

Panel (b) is make_architecture.py's diagram, unchanged. Panel (a) redraws the team's panel with the batch-64
results (the user, 2026-12-07: update the report to the poster): onset in updates at d = 20, N = 40, kappa = 10,
batch 64, median and range of the three confirmation seeds of the bracketed batch-size study
(matched_batch_data.json, column k10-<optimizer>-B64; onset = first of two evaluations with learned fraction >= 1/2).
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
INK, WIRE, MUTED = "#282631", "#646771", "#555862"
PURPLE, BLUE, GREEN = "#440154", "#31688e", "#197a57"
LILAC, ICE, MINT = "#f1e9f2", "#e6f0f5", "#ddf2e7"
COLOUR = {"sgd": "#440154", "adam": "#31688e", "muon": "#35b779"}
MARKER = {"adam": "s", "muon": "^", "sgd": "o"}
B = 64

# ---- onsets at kappa = 10, batch 64 (updates) ------------------------------------------------------------
mb = json.loads(DATA.read_text())
onsets = {}
for opt in ("muon", "adam", "sgd"):
    col = mb["columns"][f"k10-{opt}-B{B}"]
    assert col["bracketed"], opt
    runs = [r for r in col["confirm"] if "lf" in r]
    got = sorted(r["onset"] // B for r in runs if r["onset"] is not None)
    assert len(got) == len(runs) == 3, (opt, got)
    onsets[opt] = (statistics.median(got), got[0], got[-1])
print({k: v for k, v in onsets.items()})

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5, "pdf.fonttype": 42})
left, right, top, bottom = 0, 397, 0, 269           # whole figure in points; panel (b) sits at x = 195..397
SHIFT = 10                                          # room above the diagram for the panel titles
fig = plt.figure(figsize=((right - left) / 72, (bottom - top) / 72))
ax = fig.add_axes((0, 0, 1, 1), xlim=(left, right), ylim=(bottom, top), aspect="equal")
ax.axis("off")


def text(x, y, value, *, size=7.5, color=INK, align="center", **kwargs):
    ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color, **kwargs)


def inset(x0, y0, x1, y1):
    """An axes over the point-coordinate box (x0, y0)-(x1, y1) of the canvas (y grows downwards)."""
    W, H = right - left, bottom - top
    return fig.add_axes(((x0 - left) / W, 1 - (y1 - top) / H, (x1 - x0) / W, (y1 - y0) / H))


# ---- panel titles ------------------------------------------------------------------------------------------
text(3, 7, "(a) ICL emergence with different optimizers", align="left", size=7.9, weight="bold")
text(213, 7, "(b) Model architecture", align="left", size=7.9, weight="bold")

# ---- panel (a): the task -----------------------------------------------------------------------------------
text(6, 25, r"A new rule $y = w^\top x$ in each prompt", align="left", size=8.2)
for k, (x0, slope, query) in enumerate(((8, .62, .55), (100, -.75, .55))):
    sub = inset(x0, 32, x0 + 86, 86)
    sub.axis("off")
    sub.set_xlim(-1.25, 1.25)
    sub.set_ylim(-1.1, 1.1)
    sub.axhline(0, color="#b4b6bc", lw=.5)
    sub.axvline(-.35, color="#b4b6bc", lw=.5)
    sub.text(1.2, -.12, "$x$", fontsize=7, color=MUTED, ha="right", va="top")
    sub.text(-.42, 1.05, "$y$", fontsize=7, color=MUTED, ha="right", va="top")
    xs = [-.95, -.55, .15, .95] if k == 0 else [-.95, -.6, .35, .95]
    sub.plot([-1.2, 1.2], [slope * -1.2, slope * 1.2], color="#6a6c74", lw=.9, zorder=1)
    sub.scatter(xs, [slope * v for v in xs], s=11, color=INK, zorder=3)
    sub.plot([query, query], [0, slope * query], color=MUTED, lw=.6, ls=(0, (2, 1.5)), zorder=2)
    sub.scatter([query], [slope * query], s=20, marker="D", facecolor="white", edgecolor=INK, lw=.8, zorder=4)
ax.scatter([9], [98], s=10, color=INK)
text(15, 98, "given example", align="left", size=7.4)
ax.scatter([92], [98], s=16, marker="D", facecolor="white", edgecolor=INK, lw=.8)
text(98, 98, "hidden query target", align="left", size=7.4)
text(6, 113, r"Predict $y_q$ from the $N$ labeled examples", align="left", size=7.8)
text(6, 124, "with the model weights fixed at inference.", align="left", size=7.8)

# ---- panel (a): optimizer comparison -----------------------------------------------------------------------
text(6, 145, "Optimizer comparison", align="left", size=8.4, weight="bold")
text(6, 156, r"$d=20,\;N=40,\;\kappa=10$, batch 64", align="left", size=7.4, color=MUTED)
chart = inset(42, 165, 190, 240)
rows = ("muon", "adam", "sgd")
NAME = {"muon": "Muon", "adam": "Adam", "sgd": "SGD"}
for i, opt in enumerate(rows):
    med, lo, hi = onsets[opt]
    chart.errorbar(med, i, xerr=[[med - lo], [hi - med]], fmt=MARKER[opt], ms=5, color=COLOUR[opt],
                   capsize=2.4, elinewidth=1, capthick=1, zorder=3)
    chart.text(hi * 1.13, i, f"{med:,.0f}", va="center", fontsize=7.6, color=INK)
chart.set_yticks(range(len(rows)))
chart.set_yticklabels([NAME[o] for o in rows], fontsize=7.8)
chart.tick_params(axis="y", length=0, pad=6)
chart.set_ylim(len(rows) - .45, -.55)
chart.set_xscale("log")
chart.set_xlim(100, 6000)
ticks = [100, 300, 1000, 3000]
chart.set_xticks(ticks)
chart.set_xticklabels([f"{t:,}" for t in ticks], fontsize=7)
chart.minorticks_off()
for side in ("top", "right", "left"):
    chart.spines[side].set_visible(False)
chart.spines["bottom"].set_color("#888888")
chart.tick_params(axis="x", colors="#555555", length=2.5)
chart.set_xlabel(r"Training updates to ICL onset, $m^*$", fontsize=7.6, labelpad=3)
chart.patch.set_alpha(0)


# ---- panel (b): the model (make_architecture.py, shifted down by SHIFT) -------------------------------------
def wire(*points, color=WIRE, arrow=False, lw=.75):
    points = [(x, y + SHIFT) for x, y in points]
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round")
    if arrow:
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=6.8, color=color, lw=lw, shrinkA=0, shrinkB=0))


def btext(x, y, value, **kwargs):
    text(x, y + SHIFT, value, **kwargs)


def rect(x, y, w, h, **kwargs):
    ax.add_patch(Rectangle((x, y + SHIFT), w, h, **kwargs))


def tensor(x, y, w, h, *, rows, cols, edge, fill):
    rect(x, y, w, h, facecolor=fill, edgecolor=edge, lw=.8, zorder=3)
    for i in range(1, cols):
        xx = x + i * w / cols
        ax.plot([xx, xx], [y + SHIFT, y + h + SHIFT], color=edge, lw=.42, alpha=.8, zorder=3)
    for j in range(1, rows):
        yy = y + j * h / rows + SHIFT
        ax.plot([x, x + w], [yy, yy], color=edge, lw=.42, alpha=.8, zorder=3)


def operator(x, y, symbol):
    ax.add_patch(Circle((x, y + SHIFT), 5.7, edgecolor=WIRE, facecolor="white", lw=.85, zorder=3))
    btext(x, y, symbol, size=9.5, zorder=4)


btext(285, 27, r"$(x_1,y_1),\;\ldots,\;(x_N,y_N),\;(x_q,0)$", size=8.6)
wire((282, 34), (282, 51), arrow=True)
btext(289, 43, r"read-in $W_{\rm in}$", align="left")
rect(219, 52, 135, 13, facecolor=ICE, edgecolor=BLUE, lw=.75)
rect(326, 52, 28, 13, facecolor=LILAC, edgecolor=PURPLE, lw=.75)
for x, label in [(237, "h_1"), (263, r"\ldots"), (305, "h_N"), (340, "h_q")]:
    btext(x, 58.5, f"${label}$", color=PURPLE if x == 340 else BLUE, size=8)
wire((354, 58.5), (380, 58.5), (380, 215), (282, 215), color=PURPLE, arrow=True)
btext(387, 137, r"query residual $h_q$", color=PURPLE, rotation=90)
for offset, fill in [(4, "#e4e7ed"), (2, "#f2f3f6"), (0, "#fbfcfd")]:
    rect(201 + offset, 91 - offset, 159, 76, facecolor=fill, edgecolor="#b6bdc6", lw=.65, zorder=0.5)
wire((259, 65), (259, 75))
wire((259, 75), (228, 75), (228, 97), color=GREEN, arrow=True)
wire((259, 75), (281, 75), (281, 97), color=BLUE, arrow=True)
wire((340, 65), (340, 97), color=PURPLE, arrow=True)
btext(261, 70, r"all $N+1$ tokens", align="left", size=6.6, color=MUTED)
for x, symbol, edge, fill in [(228, "V", GREEN, MINT), (281, "K", BLUE, ICE), (340, "Q", PURPLE, LILAC)]:
    btext(x + 4, 81.5, f"$W_{symbol}^h$", align="left", color=edge, size=8)
    cols = 1 if symbol == "Q" else 4
    w = 4.5 if cols == 1 else 16
    tensor(x - w / 2, 98, w, 12, rows=3, cols=cols, edge=edge, fill=fill)
wire((281, 110), (281, 120), (304, 120), color=BLUE, arrow=True)
wire((340, 110), (340, 120), (316, 120), color=PURPLE, arrow=True)
operator(310, 120, r"$\times$")
wire((310, 126), (310, 154), (282, 154), color=BLUE, arrow=True)
btext(315, 133, r"scale by $\frac{1}{\sqrt{32}}$", align="left", size=7)
btext(315, 145, "softmax", align="left", size=7)
wire((228, 110), (228, 154), (270, 154), color=GREEN, arrow=True)
btext(234, 140, "weighted sum", align="left", size=7)
operator(276, 154, r"$\Sigma$")
btext(205, 161, r"head $h$", align="left", size=6.8, color=MUTED)
wire((276, 160), (276, 180), arrow=True)
btext(282, 174, "concatenate 8 heads", align="left", size=7)
tensor(231, 182, 90, 7, rows=1, cols=8, edge=BLUE, fill=ICE)
btext(326, 185.5, r"$8\!\times\!32$", align="left", color=BLUE, size=7)
wire((276, 190), (276, 209), arrow=True)
btext(282, 200, r"output projection $W_O$", align="left")
operator(276, 215, "$+$")
wire((276, 221), (276, 239), arrow=True)
btext(282, 230, r"read-out $w_{\rm out}^{\top}$", align="left")
btext(276, 247, r"$\hat y_q$", color=PURPLE, size=11)

for fmt in ("pdf", "png"):
    fig.savefig(OUT / f"architecture.{fmt}", dpi=400, facecolor="white")
plt.close(fig)
print("wrote", OUT / "architecture.pdf")
