"""Tables and figures for the scaling study, next to Nandan's original runs (no training).

  PYTHONPATH=src python -m icl.softmax_conditioning.scaling_analysis [output_folder]

Onset: the first of two consecutive evaluations at which the model has learned at least half of the
Bayes-available signal (learned fraction >= 0.5). Ours are evaluated every 10 updates, Nandan's every 100;
the same rule is applied to both. Medians over the 3 seeds (10, 11, 12); a median counts as reached only
if at least 2 of the 3 seeds reached onset.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icl.softmax_conditioning import queue as q
from icl.softmax_conditioning import scaling as S

NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
COLOUR = {"sgd": "#2a78d6", "adam": "#eb6834", "muon": "#1baf7a"}
INK, MUTED, GRID_INK = "#0b0b0b", "#52514e", "#e6e5e0"
ORDER = ("adam", "muon", "sgd")
NUDGE = {"adam": 0.94, "muon": 1.0, "sgd": 1.06}     # horizontal offsets in the onset figure
STEPS = S.PLAN["steps"]
D_AXIS = sorted(tuple(a) for a in S.PLAN["axes"] if a[1] == 31)        # dimension sweep at N = 31
N_AXIS = sorted((tuple(a) for a in S.PLAN["axes"] if a[0] == 8), key=lambda a: a[1])   # context sweep at d = 8
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRID_INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def onset(rows, threshold=0.5):
    rows = [r for r in rows if "learned_fraction" in r]
    return next((a["step"] for a, b in zip(rows, rows[1:])
                 if a["learned_fraction"] >= threshold and b["learned_fraction"] >= threshold), None)


def median_reached(values):
    got = sorted(v for v in values if v is not None)
    return got[len(values) // 2] if len(got) >= len(values) // 2 + 1 else None


def bayes_floor(d, n):
    """Query MSE/d of the Bayes predictor for isotropic, noiseless inputs: the unseen share of w."""
    return max(0.0, 1 - n / d)


def ours(d, n, opt):
    """[(metrics rows, outcome)] over the seeds that finished."""
    out = []
    for seed in S.PLAN["seeds"]:
        key = S.job(d, n, opt, seed)["id"]
        o = q.outcome(key)
        if o and o.get("status") in ("completed", "diverged"):
            out.append(([json.loads(line) for line in (S.ROOT / "runs" / key / "metrics.jsonl").open()], o))
    return out


def nandan():
    """{(d, N, optimizer, seed): (config, metrics rows)} for Nandan's saved runs on the plan's axes."""
    out = {}
    axes = {tuple(a) for a in S.PLAN["axes"]}
    for folder in (S.STUDY / "results/runs").iterdir():
        meta = folder / "training.json"
        if not meta.exists():
            continue
        c = json.loads(meta.read_text())["config"]
        seed, opt = c["model_seed"] - 300000, c["optimizer"]["name"]
        his_lr = S.PLAN["nandan_settings"].get(opt, {}).get("lr")          # his pilot reused these seeds at other rates
        if (c["d"], c["N"]) in axes and seed in S.PLAN["seeds"] and c["optimizer"]["lr"] == his_lr:
            out[(c["d"], c["N"], c["optimizer"]["name"], seed)] = (c, [json.loads(line) for line in (folder / "metrics.jsonl").open()])
    return out


def describe(values):
    got = [v for v in values if v is not None]
    m = median_reached(values)
    if m is None:
        return "not reached" if not got else f"not reached ({len(got)}/{len(values)} seeds did)"
    return f"{m:,}" + (f" ({min(got):,}–{max(got):,})" if len(got) > 1 else "") + ("" if len(got) == len(values) else f", {len(got)}/{len(values)} seeds")


def onset_figure(summary, out):
    """Onset against dimension and against context length, from the per-point summary (or its saved JSON)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"wspace": 0.22})
    for ax, points, which, label in ((axes[0], D_AXIS, 0, "input dimension d (context N = 31)"),
                                     (axes[1], N_AXIS, 1, "context length N (dimension d = 8)")):
        ticks = [p[which] for p in points]
        for opt in ORDER:
            xs = [x * NUDGE[opt] for x in ticks]                  # side by side where values coincide
            rows = [summary[f"d{d}-N{n}"] for d, n in points]
            # our dots sit on top of Nandan's slightly larger rings, so both show where they coincide
            for source, style in (("onset", dict(ls="-", marker="o", ms=4.2, mec="white", mew=0.6, lw=1.8, zorder=4)),
                                  ("nandan_onset", dict(ls=(0, (4, 3)), marker="o", ms=6, mfc="white", lw=1.1, zorder=3))):
                ys = [median_reached(r[f"{source}_{opt}"]) for r in rows]
                gap = float("nan")                                    # the line breaks where onset was never reached
                if any(y is not None for y in ys):
                    ax.plot(xs, [gap if y is None else y for y in ys], color=COLOUR[opt], **style)
                never = [x for x, y in zip(xs, ys) if y is None]
                if never:
                    ax.plot(never, [STEPS * (2.2 if source == "onset" else 3.2)] * len(never), ls="none", marker="^",
                            ms=5, color=COLOUR[opt], mfc=COLOUR[opt] if source == "onset" else "white", clip_on=False)
                if source == "onset":
                    lo = [min((v for v in r[f"onset_{opt}"] if v is not None), default=None) for r in rows]
                    hi = [max((v for v in r[f"onset_{opt}"] if v is not None), default=None) for r in rows]
                    if any(y is not None for y in ys):
                        ax.fill_between(xs, [gap if y is None else a for a, y in zip(lo, ys)],
                                        [gap if y is None else b for b, y in zip(hi, ys)],
                                        color=COLOUR[opt], alpha=0.14, lw=0, zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x) for x in ticks])
        ax.set_yscale("log")
        ax.set_ylim(8, STEPS * 4)
        ax.set_xlabel(label)
        ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("updates until in-context learning\n(median of 3 seeds)")
    axes[0].set_title("Onset against dimension", loc="left")
    axes[1].set_title("Onset against context length", loc="left")
    handles = [plt.Line2D([], [], color=COLOUR[o], lw=2, marker="o", ms=4) for o in ORDER]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.1, ls=(0, (4, 3)), marker="o", mfc="white", ms=5.5),
                plt.Line2D([], [], ls="none", marker="^", color=MUTED, ms=5)]
    fig.legend(handles, [f"{NAME[o]} (tuned, every 10 updates)" for o in ORDER] + ["Nandan's runs (his settings, every 100)",
               "never reached in 12,000 updates"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13),
               labelcolor=INK, fontsize=7.8)
    fig.savefig(out / "onset_scaling.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "onset_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    theirs = nandan()
    table, summary, lines = [], {}, []

    # ---- reproduction check: our Adam runs use Nandan's Adam settings and seeds -----------------------
    gaps, compared = [], 0
    for d, n in (tuple(a) for a in S.PLAN["axes"]):
        for seed in S.PLAN["seeds"]:
            key = S.job(d, n, "adam", seed)["id"]
            if q.outcome(key) is None or (d, n, "adam", seed) not in theirs:
                continue
            mine = {r["step"]: r for r in map(json.loads, (S.ROOT / "runs" / key / "metrics.jsonl").open())}
            his = {r["step"]: r for r in theirs[(d, n, "adam", seed)][1]}
            common = set(mine) & set(his)
            gaps.append(max(abs(mine[s][k] - his[s][k]) for s in common for k in ("normalized_mse", "learned_fraction")))
            compared += 1
    lines += ["## Check: our Adam runs reproduce Nandan's", "",
              f"Same settings (lr 3e-4, betas 0.9/0.999), seeds and GPU model: {compared} of 39 Adam runs compared at "
              f"every update Nandan evaluated (every 100, to 12,000); largest difference in validation error or learned "
              f"fraction: {max(gaps) if gaps else 'n/a'}.", ""]

    # ---- per point: onset and final error, ours and Nandan's --------------------------------------------
    for d, n in sorted((tuple(a) for a in S.PLAN["axes"]), key=lambda a: (a[0] != 8, a[0], a[1])):
        row = dict(d=d, N=n, bayes=bayes_floor(d, n))
        for opt in ORDER:
            mine = ours(d, n, opt)
            row[f"onset_{opt}"] = [onset(rows) for rows, _ in mine]
            row[f"final_{opt}"] = [o["validation"] for _, o in mine if o["status"] == "completed"]
            row[f"seeds_{opt}"] = len(mine)
            his = [theirs[(d, n, opt, s)][1] for s in S.PLAN["seeds"] if (d, n, opt, s) in theirs]
            row[f"nandan_onset_{opt}"] = [onset(rows) for rows in his]
            row[f"nandan_final_{opt}"] = [rows[-1]["normalized_mse"] for rows in his if "normalized_mse" in rows[-1]]
        table.append(row)
        summary[f"d{d}-N{n}"] = row

    lines += ["## Onset of in-context learning (updates; median over 3 seeds, range in brackets)", "",
              "Ours: tuned settings, evaluated every 10 updates. Nandan: his settings (Adam lr 3e-4; Muon lr 0.01, "
              "momentum 0.95, auxiliary Adam 1e-3; SGD lr 0.3 without momentum), evaluated every 100.", "",
              "| d | N | N/d | Adam (ours) | Muon (ours) | SGD (ours) | Muon lead | Adam (Nandan) | Muon (Nandan) | SGD (Nandan) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        a, m = median_reached(r["onset_adam"]), median_reached(r["onset_muon"])
        lead = f"{a / m:.1f}×" if a and m else "—"
        lines.append(f"| {r['d']} | {r['N']} | {r['N'] / r['d']:.2g} | " + " | ".join(describe(r[f"onset_{o}"]) for o in ORDER)
                     + f" | {lead} | " + " | ".join(describe(r[f"nandan_onset_{o}"]) for o in ORDER) + " |")

    lines += ["", "## Final validation error, MSE/d at update 12,000 (median over 3 seeds)", "",
              "| d | N | N/d | Bayes floor | Adam (ours) | Muon (ours) | SGD (ours) | Adam (Nandan) | Muon (Nandan) | SGD (Nandan) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    med = lambda v: f"{statistics.median(v):.3f}" if v else "—"
    for r in table:
        lines.append(f"| {r['d']} | {r['N']} | {r['N'] / r['d']:.2g} | {r['bayes']:.3f} | "
                     + " | ".join(med(r[f"final_{o}"]) for o in ORDER) + " | "
                     + " | ".join(med(r[f"nandan_final_{o}"]) for o in ORDER) + " |")

    onset_figure(summary, out)

    # ---- figure 2: final error against N/d, both sweeps on one axis -----------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    grid_r = [r / 100 for r in range(10, 1700)]
    ax.plot(grid_r, [max(0.0, 1 - r) for r in grid_r], color=MUTED, lw=1, ls=(0, (2, 2)), label="Bayes floor")
    for opt in ORDER:
        for points, marker in ((D_AXIS, "s"), (N_AXIS, "o")):
            xs = [n / d for d, n in points]
            ys = [statistics.median(summary[f"d{d}-N{n}"][f"final_{opt}"]) if summary[f"d{d}-N{n}"][f"final_{opt}"] else None
                  for d, n in points]
            got = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if got:
                ax.plot(*zip(*got), color=COLOUR[opt], marker=marker, ms=4.5, mec="white", lw=1.4, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_xticklabels(["¼", "½", "1", "2", "4", "8", "16"])
    ax.set_xlabel("context length ÷ dimension (N/d)")
    ax.set_ylabel("final validation MSE/d\n(median of 3 seeds)")
    ax.set_title("Final error against N/d", loc="left")
    ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=COLOUR[o], lw=2) for o in ORDER]
    handles += [plt.Line2D([], [], ls="none", marker="s", color=MUTED, ms=5), plt.Line2D([], [], ls="none", marker="o", color=MUTED, ms=5),
                plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (2, 2)))]
    ax.legend(handles, [NAME[o] for o in ORDER] + ["dimension sweep (N = 31)", "context sweep (d = 8)", "Bayes floor"],
              frameon=False, fontsize=7.6, labelcolor=INK, loc="upper right")
    fig.savefig(out / "final_error_vs_ratio.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "final_error_vs_ratio.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- figure 3: learning curves at every point (every 10 updates, one line per seed) ---------------
    points = [p for p in D_AXIS] + [p for p in N_AXIS if p != (8, 31)]
    cols = 5
    rows_n = -(-len(points) // cols)
    fig, grid = plt.subplots(rows_n, cols, figsize=(13, 2.35 * rows_n), sharex=True, sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.42})
    for ax, (d, n) in zip(grid.flat, points):
        for opt in ORDER:
            for metrics_rows, _ in ours(d, n, opt):
                rs = [r for r in metrics_rows if "learned_fraction" in r and r["step"] > 0]
                ax.plot([r["step"] for r in rs], [r["learned_fraction"] for r in rs], color=COLOUR[opt], lw=0.9, alpha=0.85)
        ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (4, 3)))
        ax.set_title(f"d = {d}, N = {n}", loc="left", fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlim(10, STEPS)
        ax.set_ylim(-0.1, 1.0)
        ax.grid(True, axis="y", color=GRID_INK, lw=0.6)
        ax.set_axisbelow(True)
    for ax in list(grid.flat)[len(points):]:
        ax.axis("off")
    for ax in grid[:, 0]:
        ax.set_ylabel("learned fraction")
    for ax in grid[-1]:
        ax.set_xlabel("update")
    fig.legend([plt.Line2D([], [], color=COLOUR[o], lw=2) for o in ORDER], [f"{NAME[o]} (3 seeds)" for o in ORDER],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99), labelcolor=INK)
    fig.savefig(out / "learning_curves.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / "learning_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    missing = [j["id"] for j in S.jobs() if q.outcome(j["id"]) is None]
    broken = [j["id"] for j in S.jobs() if (q.outcome(j["id"]) or {}).get("status") not in (None, "completed")]
    if missing or broken:
        lines += ["", f"Runs without a result: {len(missing)}; runs that did not complete: {', '.join(broken) or 'none'}"]
    (out / "scaling_summary.md").write_text("\n".join(lines) + "\n")
    (out / "scaling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else S.ROOT / "report")
