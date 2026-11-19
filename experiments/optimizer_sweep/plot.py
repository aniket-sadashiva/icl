"""Figures for the optimizer sweep.

    python plot.py results/<sweep_id>                 # writes figures/ next to this file
    python plot.py results/<sweep_id> --out figs --onset-alpha 0.5 --converge-frac 0.9

Two groups of figures:

main/         one figure per project question, comparing ONE selected config per optimizer
  10_onset_speed_curves      test risk and gain alpha vs. step, per init scale epsilon
  11_onset_speed_summary     onset step and convergence step per condition
  12_generalization          final risk and alpha at context lengths 4, 8, 31
  13_persistence             late-training risk, alpha, weight norms, post-convergence rise
  14_sensitivity             share of each optimizer's grid that reaches ICL, by learning rate

exploratory/  the whole grid, no selection rule
  01_landscape               best-over-other-hyperparameters heatmaps
  02_divergence_map          fraction of runs that diverge
  03_epsilon_sensitivity     final test risk distribution per init scale
  04_onset_vs_convergence    one point per run
  05/06_all_runs_*_lines     every run's curve, colored by learning rate
  07_all_runs_risk_density   share of runs at each (step, risk)

Definitions (also printed into selected_configs.json):
  score        mean of log10(validation risk) over training, averaged on a log-spaced
               step grid (rewards reaching low risk early and staying there)
  selection    per optimizer, the hyperparameter combination with the lowest score
               averaged over all 15 (seed, epsilon) conditions; combos with any
               diverged run are excluded. Reported numbers use test metrics.
  onset        first evaluated step with test alpha >= --onset-alpha
  convergence  first evaluated step where test risk has made --converge-frac of its
               total drop (risk <= final + (1 - frac) * (initial - final))
  final        mean over the last 10 evaluations (steps ~39k-50k), so single-step
               evaluation noise does not masquerade as a difference
  rise         final test risk / mean test risk over [convergence, 10 x convergence] - 1;
               > 0 means the solution degraded under continued training
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

from load import load_sweep

# diverged runs are all-NaN after divergence; their empty means are expected
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")

# ---------------------------------------------------------------- style
OPTIMIZERS = ["sgd", "adam", "adamw", "muon"]
LABEL = {"sgd": "SGD", "adam": "Adam", "adamw": "AdamW", "muon": "Muon"}
# fixed categorical slots 1-4 of the reference palette (identity follows the optimizer)
COLOR = {"sgd": "#2a78d6", "adam": "#eb6834", "adamw": "#1baf7a", "muon": "#eda100"}
# AdamW's selected config is close to Adam's, so it is dashed to stay visible on top
LS = {"sgd": "-", "adam": "-", "adamw": (0, (4, 2)), "muon": "-"}
FINAL_K = 10
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "font.size": 9,
    "figure.titlesize": 12,
})

# second axis of each optimizer's landscape heatmap
SECOND = {"sgd": "momentum", "adam": "beta1", "adamw": "weight_decay", "muon": "momentum"}
HP_COLS = ["lr", "momentum", "nesterov", "beta1", "beta2", "eps", "weight_decay"]


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def opt_legend(ax, opts=OPTIMIZERS, **kw):
    handles = [plt.Line2D([], [], color=COLOR[o], lw=2, ls=LS[o], marker="o", ms=5, label=LABEL[o])
               for o in opts]
    ax.legend(handles=handles, **kw)


def fmt_num(x):
    return f"{x:g}"


def log_ticks(ax, lo, hi):
    """Readable labels on a log y-axis (1-2-5 sequence inside [lo, hi])."""
    vals = [m * 10.0 ** e for e in range(-4, 4) for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    ax.set_yticks(vals)
    ax.set_yticklabels([fmt_num(v) for v in vals])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def final(X):
    """Mean over the last FINAL_K evaluations of [evals, ...]."""
    return np.nanmean(X[-FINAL_K:], axis=0)


def smooth(Y, w=9):
    """Centered rolling mean along axis 0 (edges use a shorter window)."""
    k = np.ones(w)
    num = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, Y)
    den = np.convolve(np.ones(len(Y)), k, mode="same")[:, None]
    return num / den


# ---------------------------------------------------------------- derived quantities
def first_step(mask: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Step of the first True along axis 0 of [evals, runs]; NaN when never True."""
    hit = mask.any(axis=0)
    idx = mask.argmax(axis=0)
    return np.where(hit, steps[idx].astype(float), np.nan)


def log_grid_weights(steps: np.ndarray, n: int = 200) -> np.ndarray:
    """[n, evals] linear-interpolation matrix onto a log-spaced step grid (1..max)."""
    grid = np.logspace(0, np.log10(steps[-1]), n)
    W = np.zeros((n, len(steps)))
    for i, g in enumerate(grid):
        j = np.searchsorted(steps, g)
        if steps[j] == g:
            W[i, j] = 1.0
        else:
            t = (g - steps[j - 1]) / (steps[j] - steps[j - 1])
            W[i, j - 1], W[i, j] = 1 - t, t
    return W


def derive(sweep: dict, onset_alpha: float, converge_frac: float) -> dict:
    r, m, steps = sweep["runs"], sweep["metrics"], sweep["steps"]
    diverged = r["diverged_step"] >= 0

    # combo id: identical hyperparameters (NaN-safe) within an optimizer
    keys = [r["optimizer"]] + [np.where(np.isnan(r[c]), -1.0, r[c]).astype(str) for c in HP_COLS]
    combo_str = np.array(["|".join(t) for t in zip(*keys)])
    _, combo = np.unique(combo_str, return_inverse=True)

    logv = np.log10(m["validation_risk"])
    score = (log_grid_weights(steps) @ logv).mean(axis=0)
    score[diverged | ~np.isfinite(score)] = np.inf

    risk, alpha = m["test_risk"], m["test_alpha"]
    r0, rf = risk[0], final(risk)
    onset = first_step(alpha >= onset_alpha, steps)
    conv = first_step(risk <= (rf + (1 - converge_frac) * (r0 - rf))[None], steps)
    conv[diverged] = np.nan

    # persistence: late plateau vs. early plateau [t_conv, 10 t_conv]
    tc = np.nan_to_num(conv, nan=np.inf)[None]
    early_win = (steps[:, None] >= tc) & (steps[:, None] <= 10 * tc)
    n_early = early_win.sum(axis=0)
    early = np.where(early_win, risk, 0).sum(axis=0) / np.maximum(n_early, 1)
    rise = np.where(n_early > 0, rf / early - 1, np.nan)
    rise[diverged] = np.nan

    # selected combo per optimizer
    selected, info = {}, {}
    n_combo = combo.max() + 1
    combo_score = np.full(n_combo, np.inf)
    for c in range(n_combo):
        s = score[combo == c]
        combo_score[c] = s.mean() if np.all(np.isfinite(s)) else np.inf
    for o in OPTIMIZERS:
        cand = np.unique(combo[r["optimizer"] == o])
        best = cand[np.argmin(combo_score[cand])]
        sel = np.flatnonzero(combo == best)
        selected[o] = sel
        hp = {c: float(r[c][sel[0]]) for c in HP_COLS if not np.isnan(r[c][sel[0]])}
        info[o] = {
            "hyperparameters": hp,
            "score_mean_log10_val_risk": float(combo_score[best]),
            "runs": int(len(sel)),
            "median_test_onset_step": float(np.nanmedian(onset[sel])),
            "median_test_convergence_step": float(np.nanmedian(conv[sel])),
            "median_final_test_risk": float(np.median(rf[sel])),
            "median_final_test_alpha": float(np.median(final(alpha)[sel])),
            "median_rise": float(np.nanmedian(rise[sel])),
        }
    return dict(diverged=diverged, combo=combo, score=score, combo_score=combo_score,
                onset=onset, conv=conv, rise=rise, selected=selected, info=info)


# ---------------------------------------------------------------- main figures
def eps_values(r):
    return np.unique(r["epsilon"])


def band_plot(ax, steps, Y, o, label=None):
    """Median line + min-max band over runs (columns of Y)."""
    keep = steps >= 1
    x = steps[keep]
    Y = Y[keep]
    ax.fill_between(x, np.nanmin(Y, 1), np.nanmax(Y, 1), color=COLOR[o], alpha=0.15, lw=0)
    ax.plot(x, np.nanmedian(Y, 1), color=COLOR[o], ls=LS[o], label=label)


def fig_curves(sweep, d, out):
    r, m, steps = sweep["runs"], sweep["metrics"], sweep["steps"]
    eps = eps_values(r)
    fig, axes = plt.subplots(2, len(eps), figsize=(3.0 * len(eps), 5.6), sharex=True, sharey="row")
    for j, e in enumerate(eps):
        for o in OPTIMIZERS:
            sel = d["selected"][o]
            sel = sel[r["epsilon"][sel] == e]
            band_plot(axes[0, j], steps, m["test_risk"][:, sel], o, LABEL[o])
            band_plot(axes[1, j], steps, m["test_alpha"][:, sel], o)
        axes[0, j].set_title(f"init scale ε = {e:g}")
        axes[0, j].set_yscale("log")
        log_ticks(axes[0, j], 0.1, 1)
        axes[1, j].axhline(0.5, color=MUTED, lw=0.8, ls="--")
        axes[1, j].set_xlabel("step")
        axes[1, j].set_xscale("log")
    axes[0, 0].set_ylabel("test risk (MSE / d)")
    axes[1, 0].set_ylabel("test gain α")
    opt_legend(axes[0, -1], loc="upper right")
    fig.suptitle("Onset and speed: selected config per optimizer (line = median of 3 seeds, band = min–max)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "10_onset_speed_curves")


def dodge_dots(ax, groups, values_by, ylabel, logy=True, xticklabels=None, xlabel=None, title=None):
    """groups: list of x categories; values_by[o][g] -> 1d array of values."""
    n = len(OPTIMIZERS)
    width = 0.7
    for k, o in enumerate(OPTIMIZERS):
        off = (k - (n - 1) / 2) * width / n
        for g, grp in enumerate(groups):
            v = np.asarray(values_by[o][grp], float)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            jitter = np.linspace(-0.035, 0.035, v.size) if v.size > 1 else np.zeros(1)
            ax.scatter(g + off + jitter, v, s=12, color=COLOR[o], alpha=0.55, lw=0, zorder=2)
            ax.scatter([g + off], [np.median(v)], s=55, color=COLOR[o], marker="_", lw=2.2, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(xticklabels or [str(g) for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.grid(axis="x", visible=False)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left")


def fig_onset_summary(sweep, d, out, onset_alpha, converge_frac):
    r = sweep["runs"]
    eps = list(eps_values(r))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, name in [(axes[0], "onset", f"onset step (test α ≥ {onset_alpha:g})"),
                          (axes[1], "conv", f"convergence step ({converge_frac:.0%} of risk drop)")]:
        vals = {o: {e: d[key][d["selected"][o]][r["epsilon"][d["selected"][o]] == e] for e in eps}
                for o in OPTIMIZERS}
        dodge_dots(ax, eps, vals, name, xticklabels=[f"{e:g}" for e in eps], xlabel="init scale ε",
                   title=name.split(" (")[0].capitalize())
    opt_legend(axes[1], loc="upper right", ncols=2)
    fig.suptitle("Onset and speed per condition (dots = seeds, dash = median); lower is earlier/faster",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "11_onset_speed_summary")


def fig_generalization(sweep, d, out):
    m = sweep["metrics"]
    ctx = [4, 8, 31]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, suffix, ylabel, logy in [(axes[0], "risk", "final risk (MSE / d)", True),
                                     (axes[1], "alpha", "final gain α", False)]:
        vals = {o: {c: final(m[f"context{c}_{suffix}"])[d["selected"][o]] for c in ctx} for o in OPTIMIZERS}
        dodge_dots(ax, ctx, vals, ylabel, logy=logy, xlabel="context length N (trained at N = 31)",
                   title="Risk" if suffix == "risk" else "Gain α")
        if logy:
            log_ticks(ax, 0.1, 1)
    opt_legend(axes[0], loc="upper right")
    fig.suptitle("Generalization across context length, selected configs, mean of last 10 evaluations "
                 "(dots = 15 seed × ε conditions, dash = median)", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "12_generalization")


def fig_persistence(sweep, d, out):
    m, steps = sweep["metrics"], sweep["steps"]
    late = steps >= 1000
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    norms = m["norm_q"] ** 2 + m["norm_k"] ** 2 + m["norm_v"] ** 2
    panels = [(axes[0, 0], m["test_risk"], "test risk (MSE / d)", "Test risk, late training"),
              (axes[0, 1], m["test_alpha"], "test gain α", "Gain α, late training"),
              (axes[1, 0], np.sqrt(norms), "‖(Q, K, V)‖ (Frobenius)", "Total weight norm")]
    for ax, Y, ylabel, title in panels:
        is_norm = "norm" in ylabel
        rows = (steps >= 1) if is_norm else late
        for o in OPTIMIZERS:
            sel = d["selected"][o]
            Z = Y[rows][:, sel]
            if not is_norm:
                Z = smooth(Z)
            q25, q50, q75 = np.nanpercentile(Z, [25, 50, 75], axis=1)
            ax.fill_between(steps[rows], q25, q75, color=COLOR[o], alpha=0.15, lw=0)
            ax.plot(steps[rows], q50, color=COLOR[o], ls=LS[o], label=LABEL[o])
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    opt_legend(axes[0, 0], loc="upper right")
    vals = {o: {"all": d["rise"][d["selected"][o]]} for o in OPTIMIZERS}
    dodge_dots(axes[1, 1], ["all"], vals, "late / early plateau risk − 1", logy=False,
               xticklabels=[""], title="Degradation: last-10-eval risk vs. risk over [t_conv, 10·t_conv]")
    axes[1, 1].axhline(0, color=MUTED, lw=0.8)
    xs = (np.arange(4) - 1.5) * 0.7 / 4
    axes[1, 1].set_xticks(xs)
    axes[1, 1].set_xticklabels([LABEL[o] for o in OPTIMIZERS])
    fig.suptitle("Persistence of the ICL solution, selected configs (line = median of 15 conditions, band = IQR; "
                 "risk and α smoothed over 9 evaluations)", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "13_persistence")


def fig_sensitivity(sweep, d, out):
    r, m = sweep["runs"], sweep["metrics"]
    reached = np.isfinite(d["onset"]) & ~d["diverged"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for o in OPTIMIZERS:
        sel = r["optimizer"] == o
        lrs = np.unique(r["lr"][sel])
        frac = [reached[sel & (r["lr"] == lr)].mean() for lr in lrs]
        med_on = [np.nanmedian(np.where(reached, d["onset"], np.nan)[sel & (r["lr"] == lr)])
                  if reached[sel & (r["lr"] == lr)].any() else np.nan for lr in lrs]
        best_on = [np.nanmin(np.where(reached, d["onset"], np.nan)[sel & (r["lr"] == lr)])
                   if reached[sel & (r["lr"] == lr)].any() else np.nan for lr in lrs]
        kw = dict(color=COLOR[o], ls=LS[o], marker="o", ms=7 if o == "adam" else 4, label=LABEL[o])
        axes[0].plot(lrs, frac, **kw)
        axes[1].plot(lrs, med_on, **kw)
        axes[2].plot(lrs, best_on, **kw)
    axes[0].set_ylabel("share of runs reaching ICL")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title("Share of runs reaching ICL by step 50,000", loc="left")
    axes[1].set_ylabel("onset step")
    axes[1].set_title("Median onset among runs that reach ICL", loc="left")
    axes[2].set_ylabel("onset step")
    axes[2].set_title("Fastest onset at this learning rate", loc="left")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
    for ax in axes[1:]:
        ax.set_yscale("log")
    opt_legend(axes[0], loc="lower left")
    fig.suptitle("Sensitivity to tuning: each point pools every other hyperparameter and all 15 conditions "
                 "(learning-rate scales differ between optimizers)", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "14_sensitivity")


# ---------------------------------------------------------------- exploratory figures
def fig_landscape(sweep, d, out):
    r, m = sweep["runs"], sweep["metrics"]
    final_val = final(m["validation_risk"])
    rows = [("score", "mean log10 val risk over training (selection score)"),
            ("final", "final validation risk (mean of last 10 evals)")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2))
    for i, (kind, title) in enumerate(rows):
        for j, o in enumerate(OPTIMIZERS):
            ax = axes[i, j]
            sel = r["optimizer"] == o
            p2 = SECOND[o]
            lrs = np.unique(r["lr"][sel])
            v2 = np.unique(r[p2][sel])
            # per-combo condition mean, then min over remaining hyperparameters
            combos = np.unique(d["combo"][sel])
            per = {}
            for c in combos:
                idx = np.flatnonzero(d["combo"] == c)
                if np.any(d["diverged"][idx]):
                    val = np.inf
                else:
                    val = d["combo_score"][c] if kind == "score" else final_val[idx].mean()
                key = (r["lr"][idx[0]], r[p2][idx[0]])
                per[key] = min(per.get(key, np.inf), val)
            Z = np.array([[per.get((lr, b), np.nan) for lr in lrs] for b in v2])
            shown = np.where(np.isfinite(Z), Z, np.nan)
            vmin, vmax = np.nanmin(shown), np.nanmax(shown)
            im = ax.imshow(shown, cmap=SEQ.reversed(), aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
            for (bi, li), z in np.ndenumerate(Z):
                if not np.isfinite(z):
                    ax.add_patch(plt.Rectangle((li - 0.5, bi - 0.5), 1, 1, fill=False, hatch="////",
                                               ec=MUTED, lw=0))
                    ax.text(li, bi, "div", ha="center", va="center", fontsize=7, color=INK2)
                else:
                    dark = (z - vmin) / max(vmax - vmin, 1e-12) < 0.55
                    ax.text(li, bi, f"{z:.3g}", ha="center", va="center", fontsize=6.5,
                            color="white" if dark else INK)
            ax.set_xticks(range(len(lrs)))
            ax.set_xticklabels([fmt_num(x) for x in lrs], rotation=45)
            ax.set_yticks(range(len(v2)))
            ax.set_yticklabels([fmt_num(x) for x in v2])
            ax.set_xlabel("learning rate")
            ax.set_ylabel(p2.replace("_", " ").replace("beta1", "β₁"))
            ax.grid(False)
            ax.set_title(f"{LABEL[o]}: {title}" if j == 0 else LABEL[o], loc="left")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Hyperparameter landscapes: each cell = best over the remaining hyperparameters of the "
                 "15-condition mean (lower is better; 'div' = every combo had a diverged run)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "01_landscape")


def fig_divergence(sweep, d, out):
    r = sweep["runs"]
    opts = [o for o in OPTIMIZERS if d["diverged"][r["optimizer"] == o].any()]
    if not opts:
        print("no diverged runs; skipping 02_divergence_map")
        return
    eps = eps_values(r)
    fig, axes = plt.subplots(len(opts), len(eps), figsize=(3.1 * len(eps), 2.9 * len(opts)),
                             squeeze=False)
    for i, o in enumerate(opts):
        sel = r["optimizer"] == o
        lrs = np.unique(r["lr"][sel])
        p2 = SECOND[o]
        v2 = np.unique(r[p2][sel])
        for j, e in enumerate(eps):
            ax = axes[i, j]
            Z = np.array([[d["diverged"][sel & (r["lr"] == lr) & (r[p2] == b) & (r["epsilon"] == e)].mean()
                           for lr in lrs] for b in v2])
            im = ax.imshow(np.where(Z > 0, Z, np.nan), cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
            ax.set_facecolor("white")
            for (bi, li), z in np.ndenumerate(Z):
                if z == 0:
                    ax.text(li, bi, "0", ha="center", va="center", fontsize=6.5, color=MUTED)
            for (bi, li), z in np.ndenumerate(Z):
                if z > 0:
                    ax.text(li, bi, f"{z:.0%}", ha="center", va="center", fontsize=6.5,
                            color="white" if z > 0.5 else INK)
            ax.set_xticks(range(len(lrs)))
            ax.set_xticklabels([fmt_num(x) for x in lrs], rotation=45)
            ax.set_yticks(range(len(v2)))
            ax.set_yticklabels([fmt_num(x) for x in v2])
            ax.grid(False)
            ax.set_title(f"{LABEL[o]}, ε = {e:g}", loc="left")
            if j == 0:
                ax.set_ylabel(p2.replace("_", " "))
            ax.set_xlabel("learning rate")
        fig.colorbar(im, ax=axes[i, -1], fraction=0.046, pad=0.02, label="fraction diverged")
    fig.suptitle("Divergence: fraction of runs (over seeds and remaining hyperparameters) that diverge",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "02_divergence_map")


def fig_epsilon(sweep, d, out):
    r, m = sweep["runs"], sweep["metrics"]
    eps = list(eps_values(r))
    fig, ax = plt.subplots(figsize=(11, 4))
    n = len(OPTIMIZERS)
    for k, o in enumerate(OPTIMIZERS):
        off = (k - (n - 1) / 2) * 0.8 / n
        fr = final(m["test_risk"])
        data = [fr[(r["optimizer"] == o) & (r["epsilon"] == e) & ~d["diverged"]] for e in eps]
        bp = ax.boxplot(data, positions=np.arange(len(eps)) + off, widths=0.8 / n * 0.8,
                        patch_artist=True, showfliers=True, whis=(5, 95),
                        flierprops=dict(marker=".", ms=2, mec=COLOR[o], alpha=0.4),
                        medianprops=dict(color=INK, lw=1.4))
        for b in bp["boxes"]:
            b.set(facecolor=COLOR[o], alpha=0.55, edgecolor=COLOR[o])
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=COLOR[o])
    ax.set_xticks(range(len(eps)))
    ax.set_xticklabels([f"{e:g}" for e in eps])
    ax.set_xlabel("init scale ε")
    ax.set_yscale("log")
    ax.set_ylabel("final test risk (non-diverged runs)")
    log_ticks(ax, 0.1, 100)
    ax.grid(axis="x", visible=False)
    opt_legend(ax, loc="upper right", ncols=4)
    ax.set_title("Init-scale sensitivity over the whole grid (box = IQR, whiskers = 5–95%)", loc="left")
    fig.tight_layout()
    save(fig, out, "03_epsilon_sensitivity")


def fig_onset_vs_conv(sweep, d, out, onset_alpha, converge_frac):
    r = sweep["runs"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True, sharey=True)
    for ax, o in zip(axes, OPTIMIZERS):
        sel = (r["optimizer"] == o) & np.isfinite(d["onset"]) & np.isfinite(d["conv"])
        never = (r["optimizer"] == o) & ~d["diverged"] & np.isnan(d["onset"])
        ax.scatter(d["onset"][sel], d["conv"][sel], s=3, color=COLOR[o], alpha=0.25, lw=0, rasterized=True)
        s = d["selected"][o]
        ax.scatter(d["onset"][s], d["conv"][s], s=22, color=INK, marker="x", lw=1, label="selected config")
        lim = [1, 6e4]
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"onset step (test α ≥ {onset_alpha:g})")
        n_div = int(d["diverged"][r["optimizer"] == o].sum())
        ax.set_title(f"{LABEL[o]}  (never reach ICL: {never.sum()}, diverged: {n_div})", loc="left")
    axes[0].set_ylabel(f"convergence step ({converge_frac:.0%} of risk drop)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Onset vs. convergence, one point per run", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "04_onset_vs_convergence")


def fig_all_lines(sweep, d, out, metric, name, ylabel, logy):
    r, m, steps = sweep["runs"], sweep["metrics"], sweep["steps"]
    eps = eps_values(r)
    keep = steps >= 1
    x = steps[keep]
    all_lrs = np.unique(r["lr"])
    cmap = ListedColormap([SEQ(t) for t in np.linspace(0.25, 1.0, len(all_lrs))])
    norm = BoundaryNorm(np.arange(len(all_lrs) + 1) - 0.5, len(all_lrs))
    fig, axes = plt.subplots(4, len(eps), figsize=(3.1 * len(eps), 10.5), sharex=True, sharey=True,
                             layout="constrained")
    for i, o in enumerate(OPTIMIZERS):
        for j, e in enumerate(eps):
            ax = axes[i, j]
            sel = np.flatnonzero((r["optimizer"] == o) & (r["epsilon"] == e))
            Y = m[metric][keep][:, sel]
            lr_idx = np.searchsorted(all_lrs, r["lr"][sel])
            segs = [np.column_stack([x, Y[:, k]]) for k in range(len(sel))]
            alpha = float(np.clip(40 / len(sel), 0.02, 0.35))
            lc = LineCollection(segs, colors=cmap(norm(lr_idx)), linewidths=0.5, alpha=alpha, rasterized=True)
            ax.add_collection(lc)
            dv = sel[d["diverged"][sel]]
            if dv.size:
                ds = r["diverged_step"][dv]
                # last finite value before divergence
                yi = np.searchsorted(steps, ds) - 1
                yv = m[metric][np.clip(yi, 0, None), dv]
                ax.scatter(np.maximum(steps[np.clip(yi, 0, None)], 1), yv, marker="x", s=10,
                           color="#e34948", lw=0.8, zorder=3, label="diverged")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlim(1, steps[-1])
            if i == 0:
                ax.set_title(f"ε = {e:g}")
            if j == 0:
                ax.set_ylabel(f"{LABEL[o]}\n{ylabel}")
            if i == 3:
                ax.set_xlabel("step")
    if logy:
        finite = m[metric][keep]
        lo = np.nanpercentile(finite, 0.1)
        axes[0, 0].set_ylim(lo * 0.8, 30)
    else:
        axes[0, 0].set_ylim(-0.3, 1.2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01, ticks=range(len(all_lrs)))
    cb.ax.set_yticklabels([fmt_num(v) for v in all_lrs])
    cb.set_label("learning rate")
    if logy:
        for ax in axes[:, 0]:
            log_ticks(ax, 0.1, 30)
    fig.suptitle(f"Every run: {ylabel} vs. step, colored by learning rate (red × = divergence)",
                 x=0.01, ha="left")
    save(fig, out, name)


def fig_density(sweep, d, out):
    r, m, steps = sweep["runs"], sweep["metrics"], sweep["steps"]
    eps = eps_values(r)
    keep = steps >= 1
    x = steps[keep]
    xe = np.concatenate([[x[0] / 1.2], np.sqrt(x[:-1] * x[1:]), [x[-1] * 1.05]])
    L = np.log10(m["test_risk"][keep])
    lo, hi = np.nanpercentile(L, 0.1), min(np.nanpercentile(L, 99.9), 2)
    ye = np.linspace(lo, hi, 80)
    fig, axes = plt.subplots(4, len(eps), figsize=(3.1 * len(eps), 10.5), sharex=True, sharey=True,
                             layout="constrained")
    for i, o in enumerate(OPTIMIZERS):
        for j, e in enumerate(eps):
            ax = axes[i, j]
            sel = (r["optimizer"] == o) & (r["epsilon"] == e)
            Ls = L[:, sel]
            H = np.stack([np.histogram(row[np.isfinite(row)], bins=ye)[0] for row in Ls], axis=1).astype(float)
            H /= max(sel.sum(), 1)
            H[H == 0] = np.nan
            pm = ax.pcolormesh(xe, 10 ** ye, H, cmap=SEQ, vmin=0, vmax=0.3, shading="flat", rasterized=True)
            q = np.nanpercentile(m["test_risk"][keep][:, sel], [10, 50, 90], axis=1)
            ax.plot(x, q[1], color=COLOR[o], lw=1.8)
            ax.plot(x, q[0], color=COLOR[o], lw=0.9, ls="--")
            ax.plot(x, q[2], color=COLOR[o], lw=0.9, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(False)
            if i == 0:
                ax.set_title(f"ε = {e:g}")
            if j == 0:
                ax.set_ylabel(f"{LABEL[o]}\ntest risk")
            if i == 3:
                ax.set_xlabel("step")
    fig.colorbar(pm, ax=axes, fraction=0.02, pad=0.01, label="share of runs (capped at 0.3)")
    for ax in axes[:, 0]:
        log_ticks(ax, 0.1, 100)
    fig.suptitle("Every run as a density: share of runs at each (step, test risk); "
                 "solid = median, dashed = 10th / 90th percentile", x=0.01, ha="left")
    save(fig, out, "07_all_runs_risk_density")


# ---------------------------------------------------------------- entry point
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="results/<sweep_id>")
    ap.add_argument("--out", default=str(Path(__file__).parent / "figures"))
    ap.add_argument("--onset-alpha", type=float, default=0.5)
    ap.add_argument("--converge-frac", type=float, default=0.9)
    ap.add_argument("--only", choices=["main", "exploratory"], default=None)
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    d = derive(sweep, args.onset_alpha, args.converge_frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"definitions": __doc__.split("Definitions")[1].strip(),
               "onset_alpha": args.onset_alpha, "converge_frac": args.converge_frac,
               "selected": d["info"]}
    (out / "selected_configs.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(d["info"], indent=2))

    if args.only in (None, "main"):
        main_dir = out / "main"
        fig_curves(sweep, d, main_dir)
        fig_onset_summary(sweep, d, main_dir, args.onset_alpha, args.converge_frac)
        fig_generalization(sweep, d, main_dir)
        fig_persistence(sweep, d, main_dir)
        fig_sensitivity(sweep, d, main_dir)
    if args.only in (None, "exploratory"):
        ex = out / "exploratory"
        fig_landscape(sweep, d, ex)
        fig_divergence(sweep, d, ex)
        fig_epsilon(sweep, d, ex)
        fig_onset_vs_conv(sweep, d, ex, args.onset_alpha, args.converge_frac)
        fig_all_lines(sweep, d, ex, "test_risk", "05_all_runs_risk_lines", "test risk", True)
        fig_all_lines(sweep, d, ex, "test_alpha", "06_all_runs_alpha_lines", "test gain α", False)
        fig_density(sweep, d, ex)


if __name__ == "__main__":
    main()
