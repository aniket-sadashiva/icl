"""Copy of tmp/poster-20261206/floor/floor_relative_onset.py (sha256 recorded in figures/fig5/PROVENANCE.md) with one
change for the final revision (reviewer 1): the grey region's label "too weak to learn" now reads "excluded by
reference cutoff". Same data, same computation."""
"""Floor-relative per-direction learning times: does Muon's advantage over Adam grow with the condition number?
The user, 2026-12-07, after a critique that the learned fraction (variance-weighted) cannot see the weak directions.

  python floor_relative_onset.py <poster_b64_directions.json> <output folder>

Data: the batch-64 confirmation runs (seeds 601-603, kappa 1/10/100, Adam and Muon at their bracketed batch-64
settings), per-direction error logged at every evaluation: err_j = E[((d yhat/d x_q - w) . e_j)^2] on 512 fixed
probe prompts (1 = direction ignored, 0 = learned exactly). Nothing is retrained.

Floor: the lowest err_j any one-layer linear-attention predictor yhat = x_q^T G (1/N) sum_i y_i x_i can reach with
N context examples. Minimising err_j over G_jj gives G_jj = 1/((N+1)/N lambda_j + tr S/N), the finite-N optimum
(Zhang, Frei & Bartlett), and floor_j = (tr S + lambda_j) / ((N+1) lambda_j + tr S), with tr S = d here.
(floor_j < 1/2 exactly when lambda_j > d/(N-1), the "learnable" cutoff used before.) The softmax network is close to
linear attention to first order, so this is the ceiling the optimizers race towards.

Measure: for each direction, the update at which it has closed half of the gap between its starting error and its
floor (first of two evaluations in a row at or below err_0 - (err_0 - floor)/2). Directions whose floor is above 0.7
(less than 0.3 to gain from a start near 1: too little to time reliably) are left out, the same set in every seed. Also the time until every timed direction
has closed half its gap ("all directions"), and 80%-of-gap times as a convergence check. Medians over 3 seeds.
Outputs: floor_relative_onset.json, floor_relative_onset.md, floor_relative_onset.pdf (+ .png for previewing): one
panel per kappa, updates for each direction to get half-way to its floor ("to learn the direction"), Adam vs Muon (median of 3 seeds, range
shaded), directions with floor > 0.7 greyed out; drawn in the poster figures' style (7.6 in wide, 15 pt).
"""
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
D, N, B = 20, 40, 64
MIN_GAP = 0.3
COLOUR = {"adam": "#31688e", "muon": "#35b779"}
NAME = {"adam": "Adam", "muon": "Muon"}
MARK = {1: "o", 10: "s", 100: "D"}


def spectrum(kappa):
    j = np.arange(D)
    lam = float(kappa) ** (-j / (D - 1))                 # same as core.spectrum: log-spaced 1 .. 1/kappa
    return lam * D / lam.sum()


def floor(lam):
    return (D + lam) / ((N + 1) * lam + D)


def crossing(x, err, level):
    """First of two evaluations in a row at or below level (x in updates), or None."""
    hit = (err <= level)
    for i in range(len(x) - 1):
        if hit[i] and hit[i + 1]:
            return x[i]
    return None


data = json.loads(SRC.read_text())
assert data["batch_size"] == B
runs = list(data["runs"].values())
rows, late_check = [], []
for kappa in (1, 10, 100):
    lam = spectrum(kappa)
    fl = floor(lam)
    for opt in ("adam", "muon"):
        mine = [r for r in runs if r["kappa"] == kappa and r["optimizer"] == opt]
        assert len(mine) == 3, (kappa, opt, len(mine))
        for r in mine:
            x = np.array(r["examples"], dtype=float)
            assert x[0] == 0 and np.all(x % B == 0)
            x = x / B                                       # updates
            err = np.array(r["direction_error"], dtype=float)
            assert err.shape == (len(x), D) and np.isfinite(err).all()
            late = err[x >= x[-1] * 0.9].mean(axis=0)       # last 10% of training
            for j in range(D):
                start, gap = err[0, j], err[0, j] - fl[j]
                timed = fl[j] <= 1 - MIN_GAP                  # decided by the floor alone, the same in every seed
                rows.append(dict(kappa=kappa, optimizer=opt, seed=r["seed"], j=j + 1, lam=float(lam[j]),
                                 floor=float(fl[j]), start=float(start), late=float(late[j]), timed=bool(timed),
                                 half=crossing(x, err[:, j], start - gap / 2) if timed else None,
                                 eighty=crossing(x, err[:, j], start - 0.8 * gap) if timed else None))


def med(values):
    got = [v for v in values if v is not None]
    return statistics.median(got) if len(got) * 2 > len(values) else None


# per (kappa, optimizer, direction): seed medians
cells = {}
for r in rows:
    cells.setdefault((r["kappa"], r["optimizer"], r["j"]), []).append(r)
table = []
for (kappa, opt, j), rs in sorted(cells.items()):
    table.append(dict(kappa=kappa, optimizer=opt, j=j, lam=rs[0]["lam"], floor=rs[0]["floor"], timed=rs[0]["timed"],
                      late=statistics.median(r["late"] for r in rs),
                      half=med([r["half"] for r in rs]) if rs[0]["timed"] else None,
                      eighty=med([r["eighty"] for r in rs]) if rs[0]["timed"] else None,
                      half_seeds=[r["half"] for r in rs]))
summary = {}
for kappa in (1, 10, 100):
    for opt in ("adam", "muon"):
        timed = [t for t in table if t["kappa"] == kappa and t["optimizer"] == opt and t["timed"]]
        per_seed_all = []
        for seed in sorted({r["seed"] for r in rows if r["kappa"] == kappa and r["optimizer"] == opt}):
            hs = [r["half"] for r in rows if r["kappa"] == kappa and r["optimizer"] == opt and r["seed"] == seed
                  and r["timed"]]
            per_seed_all.append(None if any(h is None for h in hs) else max(hs))
        pairs = [(t["lam"], t["half"]) for t in timed if t["half"]]
        lx, ly = [math.log(p[0]) for p in pairs], [math.log(p[1]) for p in pairs]
        mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
        spread = sum((a - mx) ** 2 for a in lx)
        slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / spread if spread > 1e-12 else None  # kappa = 1: equal
        summary[f"k{kappa}-{opt}"] = dict(timed=len(timed), all_half=med(per_seed_all), all_half_seeds=per_seed_all,
                                          slope_vs_lambda=slope,
                                          weakest_timed=max(t["j"] for t in timed))
(OUT / "floor_relative_onset.json").write_text(json.dumps(dict(rows=rows, table=table, summary=summary), indent=1))

# ---- table ----------------------------------------------------------------------------------------------------
lines = ["# Floor-relative per-direction learning times (batch 64, median of seeds 601-603)", "",
         "Updates until direction j has closed half the gap between its starting error and its floor (the best a "
         "one-layer linear-attention predictor can do with N = 40 examples). Directions with little to gain are not "
         "timed (floor above 0.7). Adam ÷ Muon > 1: Muon faster.", ""]
for kappa in (1, 10, 100):
    sa, sm = summary[f"k{kappa}-adam"], summary[f"k{kappa}-muon"]
    lines += [f"## κ = {kappa}", "",
              f"All timed directions ({sa['timed']}) past half their gap: Adam {sa['all_half']}, Muon {sm['all_half']} "
              f"updates (Adam ÷ Muon {sa['all_half'] / sm['all_half']:.2f})"
              + (f"; time grows like λ^{sa['slope_vs_lambda']:.2f} (Adam) and λ^{sm['slope_vs_lambda']:.2f} (Muon)"
                 if sa["slope_vs_lambda"] is not None else "") + ".", "",
              "| j | λ_j | floor | late error Adam / Muon | half-gap Adam | half-gap Muon | Adam ÷ Muon | 80%-gap Adam / Muon |",
              "|---|---|---|---|---|---|---|---|"]
    for j in range(1, D + 1):
        a = next(t for t in table if t["kappa"] == kappa and t["optimizer"] == "adam" and t["j"] == j)
        m = next(t for t in table if t["kappa"] == kappa and t["optimizer"] == "muon" and t["j"] == j)
        if not a["timed"]:
            lines.append(f"| {j} | {a['lam']:.3f} | {a['floor']:.2f} | {a['late']:.2f} / {m['late']:.2f} | not timed | | | |")
            continue
        ratio = f"{a['half'] / m['half']:.2f}" if a["half"] and m["half"] else "–"
        f = lambda v: "–" if v is None else f"{v:.0f}"
        lines.append(f"| {j} | {a['lam']:.3f} | {a['floor']:.2f} | {a['late']:.2f} / {m['late']:.2f} | {f(a['half'])} | "
                     f"{f(m['half'])} | {ratio} | {f(a['eighty'])} / {f(m['eighty'])} |")
    lines.append("")
(OUT / "floor_relative_onset.md").write_text("\n".join(lines))

# ---- figure: one panel per kappa, updates for each direction to get half-way to its floor ------------------------
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "xtick.color": "#555555",
                     "ytick.color": "#555555", "font.family": "serif", "mathtext.fontset": "cm",
                     "lines.linewidth": 2.2})
fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.0), sharey=True)
for ax, kappa in zip(axes, (1, 10, 100)):
    timed_j = []
    for opt in ("muon", "adam"):                         # legend order as in the other poster figures
        cell = [t for t in table if t["kappa"] == kappa and t["optimizer"] == opt and t["half"]]
        js = [t["j"] for t in cell]
        timed_j = js
        seeds = [t["half_seeds"] for t in cell]
        lo = [min(v for v in sd if v is not None) for sd in seeds]
        hi = [max(v for v in sd if v is not None) for sd in seeds]
        ax.fill_between(js, lo, hi, color=COLOUR[opt], alpha=.18, lw=0)
        ax.plot(js, [t["half"] for t in cell], color=COLOUR[opt], marker="o", ms=3.5, label=NAME[opt])
    last = max(timed_j)
    if last < D:                                         # directions too weak to learn with N examples
        ax.axvspan(last + .5, D + 4, color="#e6e6e6", lw=0, zorder=0)
        ax.text((last + D + 4.5) / 2, 40, "excluded by\nreference\ncutoff", ha="center", va="bottom", fontsize=10.5, color="#666666")
    a = {t["j"]: t["half"] for t in table if t["kappa"] == kappa and t["optimizer"] == "adam" and t["half"]}
    m = {t["j"]: t["half"] for t in table if t["kappa"] == kappa and t["optimizer"] == "muon" and t["half"]}
    ya, ym = a[last], m[last]                            # bracket: the gap at the weakest learnable direction
    ax.annotate("", xy=(last + .9, ya), xytext=(last + .9, ym),   # flat ends: visible even for a small gap
                arrowprops=dict(arrowstyle="|-|,widthA=0.35,widthB=0.35", color="#333333", lw=1.5,
                                shrinkA=0, shrinkB=0))
    ax.text(last + 1.7, math.sqrt(ya * ym), f"{ya / ym:.1f}×", ha="left", va="center", fontsize=12, color="#333333")
    ax.set_yscale("log")
    ax.set_ylim(30, 20000)
    ax.set_xlim(.5, D + 4)                               # room for the bracket label
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.minorticks_off()
    ax.set_title(rf"$\kappa = {kappa}$", loc="left")
    ax.set_xlabel("direction $j$")
axes[0].set_ylabel("updates to learn\nthe direction")
fig.tight_layout(rect=(0, 0, 1, .86), w_pad=.5)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.0),
           frameon=False, handlelength=1.8, columnspacing=1.6, borderaxespad=0)
# (direction 1 = strongest; arrows = Adam ÷ Muon at the weakest learnable direction: said in the caption)
fig.savefig(OUT / "floor_relative_onset.pdf", bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT / "floor_relative_onset.png", dpi=300, bbox_inches="tight", pad_inches=0.04)   # the poster uses it
print(json.dumps({k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                  for k, v in summary.items()}, indent=0))
worst = max(abs(r["late"] - r["floor"]) for r in rows if r["timed"])
below = sum(1 for r in rows if r["timed"] and r["late"] < r["floor"] - 0.02)
print(f"late error vs floor (timed directions): largest |difference| {worst:.3f}; runs ending >0.02 below the floor: {below}")
