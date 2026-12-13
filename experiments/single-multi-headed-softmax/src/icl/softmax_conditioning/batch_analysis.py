"""Tables and figures for the batch-size grid (no training).

  PYTHONPATH=src python -m icl.softmax_conditioning.batch_analysis [output_folder]

Reads a results folder holding every block (the merge of the hosts' local folders). Times are counted in
training prompts seen, the fair unit when batch sizes differ; updates at the chosen batch are also given.
Onset: the first of two consecutive evaluations with learned fraction >= 1/2. Direction j is learned at the
first of two consecutive evaluations with err_j < 1/2. Medians over the confirmation or sweep seeds count as
reached only when a majority of seeds reached.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icl.softmax_conditioning import batchgrid as G

G.BLOCKS = None                       # the analysis covers every block
NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
COLOUR = {"sgd": "#2a78d6", "adam": "#eb6834", "muon": "#1baf7a"}
INK, MUTED, GRID_INK = "#0b0b0b", "#52514e", "#e6e5e0"
ORDER = ("adam", "muon", "sgd")
CONDITIONS = sorted(G.PLAN["conditions"])
EXAMPLES = G.PLAN["training"]["examples"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRID_INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def onset(rows, threshold=0.5):
    """Prompts seen at onset, or None."""
    rows = [r for r in rows if "learned_fraction" in r]
    return next((a["examples"] for a, b in zip(rows, rows[1:])
                 if a["learned_fraction"] >= threshold and b["learned_fraction"] >= threshold), None)


def direction_onsets(rows, d, threshold=0.5):
    rows = [r for r in rows if r.get("direction_error")]
    return [next((a["examples"] for a, b in zip(rows, rows[1:])
                  if a["direction_error"][j] is not None and b["direction_error"][j] is not None
                  and a["direction_error"][j] < threshold and b["direction_error"][j] < threshold), None)
            for j in range(d)]


def median_reached(values):
    got = sorted(v for v in values if v is not None)
    return got[len(values) // 2] if values and len(got) >= len(values) // 2 + 1 else None


def thousands(v):
    return "never" if v is None else (f"{v / 1000:.0f}k" if v >= 10000 else f"{v / 1000:.1f}k")


def describe(j):
    keys = [k for k in G.PLAN["grids"][j["optimizer"]]]
    return ", ".join(f"{k} {j[k]:g}" for k in keys) + f", batch {j['batch_size']}"


def finished(jobs):
    """[(job, outcome, metrics rows)] for the jobs that completed."""
    out = []
    for j in jobs:
        o = G.outcome(j["id"])
        if o and o.get("status") == "completed":
            out.append((j, o, G.metrics(j["id"])))
    return out


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    lines, summary = ["# Batch-size grid: results", ""], {}
    chosen = {(k, o): G.winner(k, o)[0] for k in CONDITIONS for o in ORDER}

    # ---- 1. selections ------------------------------------------------------------------------
    lines += ["## Settings picked on the tuning seed (highest learned fraction averaged over the first "
              f"{G.PLAN['score_examples']:,} prompts)", "", "| κ | optimizer | setting | score |", "|---|---|---|---|"]
    for k in CONDITIONS:
        for o in ORDER:
            w = chosen[(k, o)]
            lines.append(f"| {k} | {NAME[o]} | {describe(w)} | {G.finished_score(w['id']):.4f} |" if w
                         else f"| {k} | {NAME[o]} | not selected | |")
    notes = G.problems()
    if notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in notes]

    # ---- 2. onset, in prompts and in updates -----------------------------------------------------
    lines += ["", "## ICL onset at the picked settings (median and range over the confirmation seeds)", "",
              "| κ | optimizer | prompts seen | updates at its batch | seeds reached | held-out MSE/d at 40 (mean) |",
              "|---|---|---|---|---|---|"]
    for k in CONDITIONS:
        for o in ORDER:
            w = chosen[(k, o)]
            if w is None:
                continue
            runs = finished(G.confirmations(k, o, w))
            ons = [onset(rows) for _, _, rows in runs]
            got = [v for v in ons if v is not None]
            held = [oc["heldout"].get("correct@40") for _, oc, _ in runs if "heldout" in oc]
            med = median_reached(ons)
            rng = f" ({thousands(min(got))}–{thousands(max(got))})" if got else ""
            updates = "never" if med is None else f"{med // w['batch_size']:,}"
            held_txt = f"{statistics.mean(held):.4f}" if held else ""
            lines.append(f"| {k} | {NAME[o]} | {thousands(med)}{rng} | {updates} | {len(got)}/{len(runs)} | {held_txt} |")
            summary[f"k{k}-{o}"] = dict(setting=G.setting_of(w), score=G.finished_score(w["id"]), onset_prompts=ons,
                                        heldout_40=held,
                                        direction_onsets=[direction_onsets(rows, 20) for _, _, rows in runs])

    # ---- 3. batch-size landscape: best score at each batch size --------------------------------
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(11.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    lines += ["", "## Best score at each batch size (over the other settings, tuning seed)", "",
              "| κ | optimizer | " + " | ".join(f"B={b}" for b in G.PLAN["batch_sizes"]) + " |",
              "|---|---|" + "---|" * len(G.PLAN["batch_sizes"])]
    for ax, k in zip(axes, CONDITIONS):
        for o in ORDER:
            best = {}
            for j, oc, rows in finished(G.tuning(k, o)):
                s = G.score(rows)
                if s is not None and s > best.get(j["batch_size"], -1):
                    best[j["batch_size"]] = s
            xs = sorted(best)
            ax.plot(xs, [best[b] for b in xs], color=COLOUR[o], lw=1.7, marker="o", ms=4, mec="white", label=NAME[o])
            lines.append(f"| {k} | {NAME[o]} | " + " | ".join(f"{best[b]:.3f}" if b in best else "–"
                                                            for b in G.PLAN["batch_sizes"]) + " |")
        ax.set_xscale("log", base=2)
        ax.set_xticks(G.PLAN["batch_sizes"], [str(b) for b in G.PLAN["batch_sizes"]])
        ax.set_title(f"κ = {k}", loc="left")
        ax.set_xlabel("batch size")
        ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
    axes[0].set_ylabel(f"learned fraction averaged over\nthe first {G.PLAN['score_examples'] // 1000}k prompts (best)")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.savefig(out / "batch_landscape.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "batch_landscape.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- 4. staircase: prompts at which each direction is learned -------------------------------
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(11.5, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    lines += ["", "## When each direction is learned (prompts seen, median over the confirmation seeds)", "",
              "| κ | optimizer | directions 1–10 | learned by the end | direction 6 ÷ direction 1 |", "|---|---|---|---|---|"]
    for ax, k in zip(axes, CONDITIONS):
        plotted = False
        for o in ORDER:
            runs = summary.get(f"k{k}-{o}", {}).get("direction_onsets", [])
            if not runs:
                continue
            med = [median_reached([r[j] for r in runs]) for j in range(20)]
            xs = [j + 1 for j in range(20) if med[j] is not None]
            if xs:
                lo = [min((r[j] for r in runs if r[j] is not None), default=None) for j in range(20)]
                hi = [max((r[j] for r in runs if r[j] is not None), default=None) for j in range(20)]
                ax.plot(xs, [med[j - 1] for j in xs], color=COLOUR[o], lw=1.7, marker="o", ms=4, mec="white",
                        label=NAME[o])
                ax.fill_between(xs, [lo[j - 1] for j in xs], [hi[j - 1] for j in xs], color=COLOUR[o], alpha=0.15, lw=0)
                plotted = True
            ratio = f"{med[5] / med[0]:.1f}×" if med[0] and med[5] else "n/a"
            lines.append(f"| {k} | {NAME[o]} | " + ", ".join(thousands(m) for m in med[:10])
                         + f" | {sum(m is not None for m in med)} / 20 | {ratio} |")
        if plotted:
            ax.set_yscale("log")
        else:
            ax.text(0.5, 0.5, "no direction learned", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_title(f"κ = {k}", loc="left")
        ax.set_xlabel("input direction (1 = strongest)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
    axes[0].set_ylabel("prompts seen when the\ndirection is learned (median)")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.savefig(out / "staircase.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "staircase.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- 5. error in each direction over training, first confirmation seed ----------------------
    ramp = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]
    shown = [1, 2, 3, 5, 7, 10, 15]
    fig, grid = plt.subplots(len(CONDITIONS), 3, figsize=(9.6, 2.3 * len(CONDITIONS)), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.34}, squeeze=False)
    for r, k in enumerate(CONDITIONS):
        for c, o in enumerate(ORDER):
            ax = grid[r, c]
            ax.set_title(f"{NAME[o]},  κ = {k}", loc="left", fontsize=8.5)
            ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
            w = chosen[(k, o)]
            runs = finished(G.confirmations(k, o, w)) if w else []
            if not runs:
                continue
            rows = [x for x in runs[0][2] if x.get("direction_error") and x["examples"] > 0]
            for colour, j in zip(ramp, shown):
                ax.plot([x["examples"] for x in rows], [x["direction_error"][j - 1] for x in rows], color=colour, lw=1.1)
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (4, 3)))
            ax.set_xscale("log")
            ax.set_ylim(-0.03, 1.3)
    for ax in grid[-1]:
        ax.set_xlabel("prompts seen (first confirmation seed)")
    fig.legend([plt.Line2D([], [], color=c, lw=2) for c in ramp], [f"dir. {j}" for j in shown], loc="upper center",
               ncol=7, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 0.95), labelcolor=INK)
    fig.savefig(out / "direction_curves.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "direction_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- 6. Nandan's dimension and context sweeps -------------------------------------------------
    sweep = G.scaling_jobs()
    if sweep:
        axes_list = sorted({(j["d"], j["N"]) for j in sweep})
        lines += ["", "## Dimension and context sweeps at κ = 1, the κ = 1 picks (onset in prompts, median of the "
                  "sweep seeds)", "", "| d | N | " + " | ".join(NAME[o] for o in ORDER) + " | final MSE/d (Adam / Muon / SGD) |",
                  "|---|---|---|---|---|---|"]
        table = {}
        for d, n in axes_list:
            cells, finals = [], []
            for o in ORDER:
                runs = finished([j for j in sweep if (j["d"], j["N"], j["optimizer"]) == (d, n, o)])
                ons = [onset(rows) for _, _, rows in runs]
                table[(d, n, o)] = median_reached(ons)
                cells.append(f"{thousands(table[(d, n, o)])} ({sum(v is not None for v in ons)}/{len(runs)})")
                finals.append(statistics.mean(oc["validation"] for _, oc, _ in runs) if runs else float("nan"))
            lines.append(f"| {d} | {n} | " + " | ".join(cells) + " | " + " / ".join(f"{v:.3f}" for v in finals) + " |")
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"wspace": 0.25})
        for ax, pts, key, label in ((a1, [p for p in axes_list if p[1] == 31], 0, "input dimension d (N = 31)"),
                                    (a2, [p for p in axes_list if p[0] == 8], 1, "context length N (d = 8)")):
            plotted = False
            for o in ORDER:
                xs = [p[key] for p in pts if table[(p[0], p[1], o)] is not None]
                if xs:
                    ax.plot(xs, [table[(p[0], p[1], o)] for p in pts if table[(p[0], p[1], o)] is not None],
                            color=COLOUR[o], lw=1.7, marker="o", ms=4, mec="white", label=NAME[o])
                    plotted = True
            if plotted:
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
            else:
                ax.text(0.5, 0.5, "no onset reached", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_xlabel(label)
            ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
        a1.set_ylabel("prompts seen at ICL onset\n(median of seeds)")
        a1.legend(frameon=False, fontsize=7.5)
        fig.savefig(out / "sweeps_onset.png", dpi=200, bbox_inches="tight")
        fig.savefig(out / "sweeps_onset.pdf", bbox_inches="tight")
        plt.close(fig)

    # ---- 7. which host ran what -------------------------------------------------------------------
    lines += ["", "## Where each block ran", "", "| block | host | runs |", "|---|---|---|"]
    for k in CONDITIONS:
        for o in ORDER:
            w = chosen[(k, o)]
            outs = [G.outcome(j["id"]) for j in G.tuning(k, o) + (G.confirmations(k, o, w) if w else [])]
            hosts = sorted({x.get("host", "?") for x in outs if x and x.get("status") != "infrastructure_failure"})
            lines.append(f"| k{k}-{o} | {', '.join(hosts)} | {sum(1 for x in outs if x)} |")
    if sweep:
        hosts = sorted({(G.outcome(j["id"]) or {}).get("host", "?") for j in sweep})
        lines.append(f"| sweeps | {', '.join(hosts)} | {sum(1 for j in sweep if G.outcome(j['id']))} |")

    (out / "batch_summary.md").write_text("\n".join(lines) + "\n")
    (out / "batch_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else G.ROOT / "report")
