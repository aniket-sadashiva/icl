"""Tables and figures for the conditioning study, read from saved outcomes and metrics (no training).

  PYTHONPATH=src python -m icl.softmax_conditioning.analysis [output_folder]

Held-out numbers use only the three confirmation seeds; the sweep seed chose the rates.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icl.softmax_conditioning.queue import OPTIMIZERS, PLAN, ROOT, block, conditions, job, outcome

NAME = {"sgd": "SGD + momentum", "adam": "Adam", "muon": "Muon"}
COLOUR = {"sgd": "#2a78d6", "adam": "#eb6834", "muon": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
CONDITIONS = sorted(conditions(), key=lambda c: (c[1], c[0]))      # kappa 1, 10, 100, then 100 rotated
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def metrics(key):
    return [json.loads(line) for line in (ROOT / "runs" / key / "metrics.jsonl").open()]


def onset(rows, threshold):
    """First of two consecutive evaluations at or above the learned-fraction threshold (softmax-onset rule)."""
    for a, b in zip(rows, rows[1:]):
        if a.get("learned_fraction", -1) >= threshold and b.get("learned_fraction", -1) >= threshold:
            return a["step"]
    return None


def direction_onsets(rows, threshold=0.5):
    """Per input direction: first of two consecutive evaluations with err_j below the threshold."""
    rows = [r for r in rows if "direction_error" in r]
    d = len(rows[0]["direction_error"]) if rows else 0
    out = []
    for j in range(d):
        hit = None
        for a, b in zip(rows, rows[1:]):
            if a["direction_error"][j] < threshold and b["direction_error"][j] < threshold:
                hit = a["step"]
                break
        out.append(hit)
    return out


def median_onset(onsets):
    """As softmax_onset.analysis.median_onset: identified once a majority of seeds has crossed."""
    observed = sorted(o for o in onsets if o is not None)
    return observed[len(onsets) // 2] if len(observed) >= len(onsets) // 2 + 1 else None


def title(condition):
    kappa, rotate = condition
    return rf"$\kappa = {kappa}$" + (", rotated" if rotate else "")


def winners():
    out = {}
    for kappa, rotate in CONDITIONS:
        for opt in OPTIMIZERS:
            jobs, best, issue = block(kappa, rotate, opt)
            confirm = [job(kappa, rotate, opt, best["lr"], s, "confirm") for s in PLAN["confirm_seeds"]] if best else []
            out[kappa, rotate, opt] = dict(sweep=jobs, best=best, issue=issue,
                                           confirm=[c for c in confirm if outcome(c["id"])])
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def legend(fig, extra=()):
    handles = [plt.Line2D([], [], color=COLOUR[o], lw=2) for o in OPTIMIZERS] + [h for h, _ in extra]
    labels = [NAME[o] for o in OPTIMIZERS] + [l for _, l in extra]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.06), labelcolor=INK)


def panels(height=3.0, sharey=True):
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(12.4, height), sharey=sharey,
                             gridspec_kw={"wspace": 0.08 if sharey else 0.25})
    for ax, condition in zip(axes, CONDITIONS):
        ax.set_title(title(condition), loc="left")
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    return fig, axes


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    W = winners()
    rows_csv, summary = [], {}

    # 1. learning-rate sweep: final error (top) and speed of onset (bottom), seed 501
    fig, grid = plt.subplots(2, len(CONDITIONS), figsize=(12.4, 5.6), sharex="col", sharey="row",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    plotted, fastest = [], {}
    for col, (kappa, rotate) in enumerate(CONDITIONS):
        top, bottom = grid[0, col], grid[1, col]
        top.set_title(title((kappa, rotate)), loc="left")
        for opt in OPTIMIZERS:
            sweep = sorted(W[kappa, rotate, opt]["sweep"], key=lambda j: j["lr"])
            pts = [(j["lr"], outcome(j["id"]), j) for j in sweep if outcome(j["id"])]
            ok = [(lr, o["validation"], onset(metrics(j["id"]), 0.5)) for lr, o, j in pts if o["status"] == "completed"]
            plotted += [v for _, v, _ in ok]
            top.plot([a for a, _, _ in ok], [b for _, b, _ in ok], color=COLOUR[opt], lw=1.6, marker="o", ms=4.5,
                     mec="white", mew=0.7, zorder=3)
            reached = [(a, c) for a, _, c in ok if c is not None]
            bottom.plot([a for a, _ in reached], [c for _, c in reached], color=COLOUR[opt], lw=1.6, marker="o",
                        ms=4.5, mec="white", mew=0.7, zorder=3)
            for a, _, c in ok:
                if c is None:
                    bottom.plot([a], [14000], marker="v", ms=5, color=COLOUR[opt], clip_on=False, zorder=4)
            fastest[kappa, rotate, opt] = min(((c, a) for a, _, c in ok if c is not None), default=(None, None))
            for lr, o, _ in pts:
                rows_csv.append(dict(kappa=kappa, rotate=rotate, optimizer=opt, lr=lr, seed=PLAN["sweep_seed"],
                                     stage="sweep", status=o["status"], validation=o.get("validation")))
                if o["status"] != "completed":
                    top.plot([lr], [1.9], marker="x", ms=6, mew=1.6, color=COLOUR[opt], clip_on=False, zorder=4)
            best = W[kappa, rotate, opt]["best"]
            if best:
                top.plot([best["lr"]], [outcome(best["id"])["validation"]], marker="o", ms=9.5, mfc="none",
                         mec=INK, mew=1.1, zorder=5)
        for ax in (top, bottom):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        bottom.set_xlabel("learning rate")
    grid[0, 0].set_ylim(min(plotted, default=0.01) * 0.8, 2.4)
    grid[1, 0].set_ylim(60, 16000)
    grid[0, 0].set_ylabel("final validation error\n(MSE / d)")
    grid[1, 0].set_ylabel("updates to onset\n(half the Bayes signal)")
    ring = plt.Line2D([], [], marker="o", ms=9, mfc="none", mec=INK, ls="none")
    cross = plt.Line2D([], [], marker="x", ms=6, mew=1.6, color=MUTED, ls="none")
    tri = plt.Line2D([], [], marker="v", ms=5, color=MUTED, ls="none")
    legend(fig, [(ring, "selected rate"), (cross, "diverged"), (tri, "no onset by 12k")])
    fig.savefig(out / "learning_rate_sweep.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "learning_rate_sweep.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. training trajectories of the winners (confirmation seeds)
    fig, axes = panels()
    for ax, (kappa, rotate) in zip(axes, CONDITIONS):
        for opt in OPTIMIZERS:
            for c in W[kappa, rotate, opt]["confirm"]:
                rows = [r for r in metrics(c["id"]) if "normalized_mse" in r]
                ax.plot([max(r["step"], 1) for r in rows], [r["normalized_mse"] for r in rows],
                        color=COLOUR[opt], lw=1.1, alpha=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("update")
    axes[0].set_ylabel("validation error (MSE / d)\n1 = predict zero")
    legend(fig)
    fig.savefig(out / "training_trajectories.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "training_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. held-out error and onset per winner
    table = []
    for kappa, rotate in CONDITIONS:
        for opt in OPTIMIZERS:
            w = W[kappa, rotate, opt]
            if not w["best"]:
                table.append(dict(kappa=kappa, rotate=rotate, optimizer=opt, lr=None, issue=w["issue"]))
                continue
            results = [outcome(c["id"]) for c in w["confirm"]]
            done = [r for r in results if r["status"] == "completed"]
            ons = [onset(metrics(c["id"]), 0.5) for c in w["confirm"]]
            on1 = [onset(metrics(c["id"]), 0.1) for c in w["confirm"]]
            row = dict(kappa=kappa, rotate=rotate, optimizer=opt, lr=w["best"]["lr"], seeds=len(results), completed=len(done),
                       heldout_40=mean([r["heldout"]["correct@40"] for r in done]),
                       heldout_40_min=min([r["heldout"]["correct@40"] for r in done], default=None),
                       heldout_40_max=max([r["heldout"]["correct@40"] for r in done], default=None),
                       equal_weight=mean([r["equal_weight"] for r in done]),
                       directions_learned=mean([sum(e is not None and e < 0.5 for e in r["per_direction"]) for r in done]),
                       onset_half=ons, onset_tenth=on1,
                       onset_half_median=median_onset(ons) if ons else None)
            for k in PLAN["heldout"]["contexts"]:
                row[f"correct@{k}"] = mean([r["heldout"][f"correct@{k}"] for r in done])
                row[f"bayes@{k}"] = mean([r["heldout"][f"bayes@{k}"] for r in done])
            for label in ("zeroed", "shuffled"):
                row[f"{label}@40"] = mean([r["heldout"][f"{label}@40"] for r in done])
            table.append(row)
            for r, c in zip(results, w["confirm"]):
                rows_csv.append(dict(kappa=kappa, rotate=rotate, optimizer=opt, lr=c["lr"], seed=c["seed"], stage="confirm",
                                     status=r["status"], validation=r.get("validation"),
                                     heldout_40=r.get("heldout", {}).get("correct@40"), equal_weight=r.get("equal_weight"),
                                     onset_half=onset(metrics(c["id"]), 0.5)))
    summary["winners"] = table

    # held-out error vs context length, with the Bayes floor (it depends on kappa when k < d)
    fig, axes = panels()
    ks = PLAN["heldout"]["contexts"]
    for ax, (kappa, rotate) in zip(axes, CONDITIONS):
        floor = None
        for opt in OPTIMIZERS:
            row = next(r for r in table if r["kappa"] == kappa and r["rotate"] == rotate and r["optimizer"] == opt)
            if row.get("lr") is None:
                continue
            ax.plot(ks, [row[f"correct@{k}"] for k in ks], color=COLOUR[opt], lw=1.6, marker="o", ms=4.5, mec="white", mew=0.7)
            floor = [row[f"bayes@{k}"] for k in ks]
        if floor is not None:
            ax.plot(ks, floor, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_ylim(0, 2.0)
        ax.set_xlabel("in-context examples")
    axes[0].set_ylabel("held-out error (MSE / d)\nmean of 3 fresh seeds")
    legend(fig, [(plt.Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 3))), "Bayes floor")])
    fig.savefig(out / "context_length.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "context_length.pdf", bbox_inches="tight")
    plt.close(fig)

    # per-direction error of the winners
    fig, axes = panels()
    for ax, (kappa, rotate) in zip(axes, CONDITIONS):
        for opt in OPTIMIZERS:
            for c in W[kappa, rotate, opt]["confirm"]:
                r = outcome(c["id"])
                if r["status"] == "completed":
                    ax.plot(range(1, PLAN["d"] + 1), r["per_direction"], color=COLOUR[opt], lw=1.2, marker="o",
                            ms=2.8, mec="white", mew=0.4)
        ax.set_yscale("log")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel(("eigen-direction" if rotate else "input direction") + " (1 = strongest)")
    axes[0].set_ylabel("final error in that direction\n1 = ignored, 0 = learned")
    legend(fig)
    fig.savefig(out / "per_direction.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "per_direction.pdf", bbox_inches="tight")
    plt.close(fig)

    # direction-by-direction learning curves (the staircase), first confirmation seed
    ramp = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"]
    shown = [1, 4, 8, 12, 16, 20]
    fig, grid = plt.subplots(len(CONDITIONS), 3, figsize=(9.6, 2.3 * len(CONDITIONS)), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.32})
    staircase = []
    for r_i, (kappa, rotate) in enumerate(CONDITIONS):
        for c_i, opt in enumerate(("sgd", "adam", "muon")):
            ax = grid[r_i, c_i]
            ax.grid(True, axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"{NAME[opt]},  " + title((kappa, rotate)), loc="left", fontsize=8.5)
            confirm = W[kappa, rotate, opt]["confirm"]
            for c in confirm:
                ons = direction_onsets(metrics(c["id"]))
                staircase.append(dict(kappa=kappa, rotate=rotate, optimizer=opt, seed=c["seed"], direction_onsets=ons))
            if not confirm:
                continue
            rows = [r for r in metrics(confirm[0]["id"]) if "direction_error" in r and r["step"] >= 100]
            for colour, j in zip(ramp, shown):
                ax.plot([r["step"] for r in rows], [r["direction_error"][j - 1] for r in rows], color=colour, lw=1.3)
            ax.set_xscale("log")
            ax.set_ylim(-0.03, 1.25)
    for ax in grid[-1]:
        ax.set_xlabel("update")
    for ax in grid[:, 0]:
        ax.set_ylabel("error in direction j\n1 = ignored, 0 = learned")
    fig.legend([plt.Line2D([], [], color=c, lw=2) for c in ramp],
               [f"direction {j}" + (" (strongest)" if j == 1 else " (weakest)" if j == 20 else "") for j in shown],
               loc="upper center", ncol=6, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 0.935), labelcolor=INK)
    fig.savefig(out / "direction_staircase.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "direction_staircase.pdf", bbox_inches="tight")
    plt.close(fig)
    summary["direction_onsets"] = staircase
    lines_dir = ["| condition | optimizer | median update at which direction j is learned (err_j < 0.5): j = 1, 5, 10, 15, 20 |"
                 " directions learned by the end (median) |", "|---|---|---|---|"]
    for kappa, rotate in CONDITIONS:
        for opt in OPTIMIZERS:
            runs = [x["direction_onsets"] for x in staircase
                    if x["kappa"] == kappa and x["rotate"] == rotate and x["optimizer"] == opt]
            if not runs:
                continue
            cells = []
            for j in (1, 5, 10, 15, 20):
                m = median_onset([r[j - 1] for r in runs])
                cells.append("not by 12k" if m is None else str(m))
            learned = sorted(sum(o is not None for o in r) for r in runs)[len(runs) // 2]
            lines_dir.append(f"| {kappa}{' rotated' if rotate else ''} | {NAME[opt]} | {', '.join(cells)} | {learned} |")
    (out / "direction_onsets.md").write_text("\n".join(lines_dir) + "\n")

    with (out / "runs.csv").open("w", newline="") as handle:
        fields = ["kappa", "rotate", "optimizer", "lr", "seed", "stage", "status", "validation", "heldout_40",
                  "equal_weight", "onset_half"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_csv)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fmt = lambda v, p=4: "n/a" if v is None else f"{v:.{p}f}"
    lines = ["| condition | optimizer | lr | seeds completed | held-out MSE/d at 40 (mean, min-max) | with zeroed / shuffled labels |"
             " equal-weight direction error | directions with error < 0.5 (of 20) | onset at this lr, per seed | fastest onset in the sweep (lr) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        label = f"{r['kappa']}{' rotated' if r['rotate'] else ''}"
        if r.get("lr") is None:
            lines.append(f"| {label} | {NAME[r['optimizer']]} | none selected: {r.get('issue')} | | | | | | | |")
            continue
        lines.append(f"| {label} | {NAME[r['optimizer']]} | {r['lr']:g} | {r['completed']}/{r['seeds']} | {fmt(r['heldout_40'])} "
                     f"({fmt(r['heldout_40_min'])}-{fmt(r['heldout_40_max'])}) | {fmt(r['zeroed@40'], 3)} / {fmt(r['shuffled@40'], 3)} | "
                     f"{fmt(r['equal_weight'])} | "
                     f"{fmt(r['directions_learned'], 1)} | {', '.join('censored' if o is None else str(o) for o in r['onset_half'])} | "
                     + ("none" if fastest[r['kappa'], r['rotate'], r['optimizer']][0] is None else
                        f"{fastest[r['kappa'], r['rotate'], r['optimizer']][0]} ({fastest[r['kappa'], r['rotate'], r['optimizer']][1]:g})") + " |")
    direction_file = out / "directionality.json"
    if direction_file.exists():
        import statistics
        lines += ["", "Directionality on the plateau (median over Q, K, V, output; states from the Adam run at its selected rate):", "",
                  "| condition | update | gradient strength s_k/s_1, k = 1..6 | Muon step / Adam step at the selected rates, k = 1..6 |",
                  "|---|---|---|---|"]
        for r in json.loads(direction_file.read_text()):
            hidden = [row for row in r["rows"] if "muon_move" in row]
            rel = [statistics.median(row["strength"][k] / row["strength"][0] for row in hidden) for k in range(6)]
            ratio = [statistics.median(r["muon_lr"] * row["muon_move"][k] / (r["adam_lr"] * row["adam_move"][k])
                                       for row in hidden if row["adam_move"][k] > 0) for k in range(6)]
            lines.append(f"| {int(r['job']['kappa'])}{' rotated' if r['job'].get('rotate') else ''} | {r['step']} | "
                         + ", ".join(f"{v:.2f}" for v in rel) + " | " + ", ".join(f"{v:.2f}" for v in ratio) + " |")
    notes = []
    for (kappa, rotate, opt), w in W.items():          # would a late spike have changed the pick?
        if not w["best"]:
            continue
        tail = []
        for j in w["sweep"]:
            rows = [r for r in metrics(j["id"]) if "normalized_mse" in r] if outcome(j["id"]) and outcome(j["id"])["status"] == "completed" else []
            if rows:
                tail.append((sum(r["normalized_mse"] for r in rows[-10:]) / len(rows[-10:]), j["lr"]))
        alternative = min(tail)[1] if tail else None
        if alternative is not None and alternative != w["best"]["lr"]:
            notes.append(f"- {kappa}{' rotated' if rotate else ''} {NAME[opt]}: selected {w['best']['lr']:g} on the final "
                         f"evaluation; the mean of the last 10 evaluations would pick {alternative:g}")
    lines += ["", "Selection check (final evaluation vs. mean of the last 1,000 updates): "
              + ("every pick agrees." if not notes else "")] + notes
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report")
