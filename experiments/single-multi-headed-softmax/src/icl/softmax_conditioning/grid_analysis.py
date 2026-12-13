"""Tables and figures for the grid study (no training).

  PYTHONPATH=src python -m icl.softmax_conditioning.grid_analysis [output_folder]

The tuning seed chose the settings; every reported number comes from the confirmation seeds.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icl.softmax_conditioning import grid as G
from icl.softmax_conditioning import queue as q

NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
COLOUR = {"sgd": "#2a78d6", "adam": "#eb6834", "muon": "#1baf7a"}
INK, MUTED, GRID_INK = "#0b0b0b", "#52514e", "#e6e5e0"
ORDER = ("adam", "muon", "sgd")
CONDITIONS = sorted(G.conditions(), key=lambda c: (c[1], c[0]))
D = 20
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRID_INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def title(c):
    return rf"$\kappa = {c[0]}$" + (", rotated" if c[1] else "")


def label(c):
    return f"κ = {c[0]}" + (" rotated" if c[1] else "")


TRIANGLE = {"adam": 1.3, "muon": 1.65, "sgd": 2.1}      # stagger the "not learned" markers so none hides another


def onset(rows, threshold=0.5):
    rows = [r for r in rows if "learned_fraction" in r]
    return next((a["step"] for a, b in zip(rows, rows[1:])
                 if a["learned_fraction"] >= threshold and b["learned_fraction"] >= threshold), None)


def direction_onsets(rows, threshold=0.5):
    rows = [r for r in rows if r.get("direction_error")]
    out = []
    for j in range(D):
        out.append(next((a["step"] for a, b in zip(rows, rows[1:])
                         if a["direction_error"][j] is not None and b["direction_error"][j] is not None
                         and a["direction_error"][j] < threshold and b["direction_error"][j] < threshold), None))
    return out


def median_censored(values):
    """Median when a majority observed it; None means 'not reached' for the median seed."""
    observed = sorted(v for v in values if v is not None)
    return observed[len(values) // 2] if len(observed) >= len(values) // 2 + 1 else None


def describe(j):
    return ", ".join(f"{k} {j[k]:g}" for k in G.GRID["grids"][j["optimizer"]])


def confirmed(c, opt, criterion):
    chosen, _ = G.winners(*c, opt)
    if not chosen:
        return None, []
    w = chosen[criterion]
    runs = [G.job(*c, opt, G.setting_of(w), s, "confirm") for s in G.GRID["confirm_seeds"]]
    return w, [r for r in runs if (q.outcome(r["id"]) or {}).get("status") == "completed"]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    summary, lines = {}, []
    steps_cap = G.GRID["steps"]

    # ---- 1. selected settings and confirmed results ------------------------------------------
    lines += ["## Selected settings (tuning seed) and confirmed results (5 fresh seeds)", "",
              "| condition | optimizer | fastest setting | onset, median (range) | most accurate setting | "
              "held-out MSE/d at 40, mean (range) | equal-weight direction error |", "|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        for opt in ORDER:
            wf, fast_runs = confirmed(c, opt, "fast")
            wa, acc_runs = confirmed(c, opt, "accurate")
            if wf is None:
                lines.append(f"| {label(c)} | {NAME[opt]} | not selected | | | | |")
                continue
            ons = [onset(G.metrics(r["id"])) for r in fast_runs]
            held = [q.outcome(r["id"])["heldout"]["correct@40"] for r in acc_runs]
            eq = [q.outcome(r["id"])["equal_weight"] for r in acc_runs if q.outcome(r["id"])["equal_weight"] is not None]
            on_txt = (f"{median_censored(ons)} ({min(o for o in ons if o is not None)}–{max(o for o in ons if o is not None)})"
                      if any(o is not None for o in ons) else "not reached")
            lines.append(f"| {label(c)} | {NAME[opt]} | {describe(wf)} | {on_txt} | {describe(wa)} | "
                         f"{statistics.mean(held):.4f} ({min(held):.4f}–{max(held):.4f}) | "
                         f"{statistics.mean(eq):.3f} |" if held and eq else
                         f"| {label(c)} | {NAME[opt]} | {describe(wf)} | {on_txt} | {describe(wa)} | n/a | n/a |")
            summary[f"{c[0]}{'r' if c[1] else ''}-{opt}"] = dict(
                fast=G.setting_of(wf), accurate=G.setting_of(wa), onset_fast=ons, heldout_accurate=held,
                equal_weight_accurate=eq,
                direction_onsets_fast=[direction_onsets(G.metrics(r["id"])) for r in fast_runs],
                direction_onsets_accurate=[direction_onsets(G.metrics(r["id"])) for r in acc_runs])

    # ---- 2. the staircase: when is each direction learned? ------------------------------------
    for criterion in ("fast", "accurate"):
        fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(12.4, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
        table = [f"## When each direction is learned ({criterion} settings): median update over 5 seeds at which "
                 "err_j < 0.5 for two consecutive evaluations", "",
                 "| condition | optimizer | directions 1–10 | directions learned by update 2,000 / 12,000 | "
                 "update of direction 6 ÷ direction 1 |", "|---|---|---|---|---|"]
        for ax, c in zip(axes, CONDITIONS):
            for opt in ORDER:
                key = f"{c[0]}{'r' if c[1] else ''}-{opt}"
                if key not in summary:
                    continue
                runs = summary[key][f"direction_onsets_{criterion}"]
                if not runs:
                    continue
                med = [median_censored([r[j] for r in runs]) for j in range(D)]
                lo = [min((r[j] for r in runs if r[j] is not None), default=None) for j in range(D)]
                hi = [max((r[j] for r in runs if r[j] is not None), default=None) for j in range(D)]
                xs = [j + 1 for j in range(D) if med[j] is not None]
                ax.plot(xs, [med[j - 1] for j in xs], color=COLOUR[opt], lw=1.7, marker="o", ms=4, mec="white",
                        mew=0.6, zorder=3, label=NAME[opt])
                ax.fill_between(xs, [lo[j - 1] for j in xs], [hi[j - 1] for j in xs], color=COLOUR[opt], alpha=0.15,
                                lw=0, zorder=2)
                never = [j + 1 for j in range(D) if med[j] is None]
                if never:
                    ax.plot(never, [steps_cap * TRIANGLE[opt]] * len(never), ls="none", marker="^", ms=4.5,
                            color=COLOUR[opt], clip_on=False, zorder=4)
                by2k = statistics.median(sum(o is not None and o <= 2000 for o in r) for r in runs)
                by12k = statistics.median(sum(o is not None for o in r) for r in runs)
                ratio = f"{med[5] / med[0]:.1f}×" if med[0] and med[5] else "n/a"
                table.append(f"| {label(c)} | {NAME[opt]} | " + ", ".join("—" if m is None else str(m) for m in med[:10])
                             + f" | {by2k:g} / {by12k:g} | {ratio} |")
            ax.set_yscale("log")
            ax.set_ylim(8, steps_cap * 2.6)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_xlabel(("eigen-direction" if c[1] else "input direction") + " (1 = strongest)")
            ax.set_title(title(c), loc="left")
            ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("update at which the direction\nis learned (median of 5 seeds)")
        handles = [plt.Line2D([], [], color=COLOUR[o], lw=2, marker="o", ms=4) for o in ORDER]
        handles.append(plt.Line2D([], [], ls="none", marker="^", ms=5, color=MUTED))
        fig.legend(handles, [NAME[o] for o in ORDER] + ["not learned by 12,000 updates"], loc="upper center", ncol=4,
                   frameon=False, bbox_to_anchor=(0.5, 1.08), labelcolor=INK)
        fig.savefig(out / f"staircase_{criterion}.png", dpi=200, bbox_inches="tight")
        fig.savefig(out / f"staircase_{criterion}.pdf", bbox_inches="tight")
        plt.close(fig)
        lines += [""] + table

    # ---- 3. error per direction over training, one seed, fastest settings ----------------------
    ramp = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]
    shown = [1, 2, 3, 5, 7, 10, 15]
    fig, grid = plt.subplots(len(CONDITIONS), 3, figsize=(9.6, 2.3 * len(CONDITIONS)), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.34})
    for r_i, c in enumerate(CONDITIONS):
        for c_i, opt in enumerate(ORDER):
            ax = grid[r_i, c_i]
            wf, runs = confirmed(c, opt, "fast")
            ax.set_title(f"{NAME[opt]},  {title(c)}", loc="left", fontsize=8.5)
            ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
            ax.set_axisbelow(True)
            if not runs:
                continue
            rows = [r for r in G.metrics(runs[0]["id"]) if r.get("direction_error") and r["step"] > 0]
            for colour, j in zip(ramp, shown):
                ax.plot([r["step"] for r in rows], [r["direction_error"][j - 1] for r in rows], color=colour, lw=1.2)
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (4, 3)))
            ax.set_xscale("log")
            ax.set_xlim(10, steps_cap)
            ax.set_ylim(-0.03, 1.3)
    for ax in grid[-1]:
        ax.set_xlabel("update (first confirmation seed)")
    for ax in grid[:, 0]:
        ax.set_ylabel("error in direction j")
    fig.legend([plt.Line2D([], [], color=c, lw=2) for c in ramp],
               [f"dir. {j}" + (" (strongest)" if j == 1 else "") for j in shown],
               loc="upper center", ncol=7, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.94), labelcolor=INK)
    fig.savefig(out / "direction_curves_fast.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "direction_curves_fast.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- 4. tuning landscape: best over the other settings, per learning rate ------------------
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(12.4, 5.4), sharex="col", sharey="row",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.14})
    for col, c in enumerate(CONDITIONS):
        for opt in ORDER:
            pts = {}
            for j in G.tuning(*c, opt):
                o = q.outcome(j["id"])
                if not q.usable(o):
                    continue
                score = G.fast_score(j["id"])
                best_s, best_v = pts.get(j["lr"], (None, None))
                pts[j["lr"]] = (score if best_s is None or (score is not None and score > best_s) else best_s,
                                o["validation"] if best_v is None or o["validation"] < best_v else best_v)
            lrs = sorted(pts)
            axes[0, col].plot(lrs, [pts[lr][0] for lr in lrs], color=COLOUR[opt], lw=1.6, marker="o", ms=4, mec="white")
            axes[1, col].plot(lrs, [pts[lr][1] for lr in lrs], color=COLOUR[opt], lw=1.6, marker="o", ms=4, mec="white")
        axes[0, col].set_title(title(c), loc="left")
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
            ax.set_axisbelow(True)
        axes[1, col].set_yscale("log")
        axes[1, col].set_xlabel("learning rate")
    axes[0, 0].set_ylabel("speed score, first 2,000 updates\n(best over other settings)")
    axes[1, 0].set_ylabel("final validation MSE/d\n(best over other settings)")
    fig.legend([plt.Line2D([], [], color=COLOUR[o], lw=2) for o in ORDER], [NAME[o] for o in ORDER], loc="upper center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), labelcolor=INK)
    fig.savefig(out / "tuning_landscape.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "tuning_landscape.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- which device ran each condition (a condition must never mix devices) ---------------------
    lines += ["", "## Device per condition", "", "| condition | device | runs |", "|---|---|---|"]
    for c in CONDITIONS:
        outs = [q.outcome(j["id"]) for opt in ORDER for j in G.tuning(*c, opt) + G.confirmations(*c, opt)]
        devices = sorted({o.get("device", "?") for o in outs if o and o.get("status") == "completed"})
        flag = "" if len(devices) <= 1 else "  **MIXED - comparisons in this condition are not paired**"
        lines.append(f"| {label(c)} | {', '.join(devices) or 'n/a'}{flag} | {sum(1 for o in outs if o)} |")

    issues = G.problems()
    if issues:
        lines += ["", "Needs attention:"] + [f"- {i}" for i in issues]
    (out / "grid_summary.md").write_text("\n".join(lines) + "\n")
    (out / "grid_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else G.ROOT / "report")
