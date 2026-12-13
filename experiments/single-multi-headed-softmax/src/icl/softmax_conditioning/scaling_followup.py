"""Two follow-ups to the scaling study. Neither trains anything new.

  PYTHONPATH=src python -m icl.softmax_conditioning.scaling_followup replays [optimizer ...]   every-update replays (GPU)
  PYTHONPATH=src python -m icl.softmax_conditioning.scaling_followup analyse    tables and figures

1. Every-update onsets where Adam and Muon are one evaluation apart: (d, N) = (4, 31) and (8, 127).
   Each run there is replayed at every update with icl.softmax_conditioning.replay, which must reproduce the
   logged evaluations exactly: Adam and Muon over updates 0-300, SGD (whose onsets come about ten times later)
   over updates 0-2,000. Onset keeps the
   study's rule, the first of two consecutive evaluations with learned fraction >= 0.5; consecutive
   evaluations are now consecutive updates.
2. Onset relative to each run's own level, for every run. A run's level is its median learned fraction over
   the last 1,000 updates (its last 101 evaluations). Its relative onset is the first of two consecutive
   evaluations (every 10 updates) at or above half that level. A run whose level is below 0.05 did not
   learn (runs that never learn stay within 0.01 of zero) and has no relative onset.

Output goes to artifacts/softmax-scaling/report/followup/.
"""
import json
import statistics
import sys
from pathlib import Path

from icl.softmax_conditioning import scaling as S
from icl.softmax_conditioning import scaling_analysis as A      # sets the Agg backend and the figure style
import matplotlib.pyplot as plt

FINE_POINTS = ((4, 31), (8, 127))
FINE_OPTIMIZERS = ("adam", "muon", "sgd")
WINDOWS = {"adam": (0, 300), "muon": (0, 300), "sgd": (0, 2000)}     # each covers that optimizer's onsets
LEVEL_TAIL = 1000            # the last updates of training that define a run's level
LEARNED = 0.05               # the lowest level that counts as having learned
OUT = S.ROOT / "report" / "followup"
# direct labels in the relative-onset figure: (x of the point, factor on its median) where the lines are apart
LABEL_AT = ({"adam": (32, 1.7), "muon": (32, 0.6), "sgd": (16, 1.75)},
            {"adam": (7, 1.5), "muon": (7, 0.68), "sgd": (31, 1.6)})


def folder_of(d, n, opt, seed):
    return S.ROOT / "runs" / S.job(d, n, opt, seed)["id"]


def replay_file(folder, window):
    return folder / f"replay_{window[0]}_{window[1]}_every1.jsonl"


def read_rows(path):
    return [json.loads(line) for line in Path(path).open()]


def replays(optimizers=FINE_OPTIMIZERS):
    from icl.softmax_conditioning import replay as R      # sets the cuBLAS and thread settings before torch loads
    gaps = {}
    for d, n in FINE_POINTS:
        for opt in optimizers:
            for seed in S.PLAN["seeds"]:
                folder = folder_of(d, n, opt, seed)
                rows, gap = R.replay(folder, *WINDOWS[opt], every=1, device="cuda")
                gaps[folder.name] = gap
                print(f"{folder.name}: updates {rows[0]['step']}-{rows[-1]['step']}, "
                      f"largest difference from the logged evaluations {gap}", flush=True)
    bad = {key: gap for key, gap in gaps.items() if gap != 0.0}
    if bad:
        raise SystemExit(f"replays do not reproduce the logged runs: {bad}")
    print(f"{len(gaps)} replays reproduce their logged evaluations exactly")


def level(rows, steps=None):
    """Median learned fraction over the last LEVEL_TAIL updates; None if the run stopped before the end."""
    steps = S.PLAN["steps"] if steps is None else steps
    rows = [r for r in rows if "learned_fraction" in r]
    if not rows or rows[-1]["step"] < steps:
        return None
    return statistics.median(r["learned_fraction"] for r in rows if r["step"] >= steps - LEVEL_TAIL)


def relative_onset(rows, lvl):
    """First of two consecutive evaluations at or above half the run's level; None if it did not learn."""
    if lvl is None or lvl < LEARNED:
        return None
    return A.onset(rows, threshold=lvl / 2)


def fine_results():
    """{(d, N, optimizer): [per seed: every-10 onset, every-update onset, replayed rows]}"""
    out = {}
    for d, n in FINE_POINTS:
        for opt in FINE_OPTIMIZERS:
            got = []
            for seed in S.PLAN["seeds"]:
                folder, window = folder_of(d, n, opt, seed), WINDOWS[opt]
                rows = read_rows(replay_file(folder, window))
                steps = [r["step"] for r in rows]
                if steps != list(range(window[0], window[1] + 1)):
                    raise SystemExit(f"{replay_file(folder, window)} does not cover every update {window[0]}-{window[1]}")
                got.append(dict(seed=seed, every10=A.onset(read_rows(folder / "metrics.jsonl")),
                                every1=A.onset(rows), rows=rows))
            out[(d, n, opt)] = got
    return out


def relative_results():
    """{"d{d}-N{n}": levels, relative onsets and 0.5 onsets of every seed, per optimizer}"""
    summary = {}
    for d, n in (tuple(a) for a in S.PLAN["axes"]):
        row = dict(d=d, N=n)
        for opt in A.ORDER:
            runs = [rows for rows, _ in A.ours(d, n, opt)]
            levels = [level(rows) for rows in runs]
            row[f"level_{opt}"] = levels
            row[f"relative_onset_{opt}"] = [relative_onset(rows, lvl) for rows, lvl in zip(runs, levels)]
            row[f"onset_{opt}"] = [A.onset(rows) for rows in runs]
        summary[f"d{d}-N{n}"] = row
    return summary


def lead(adam, muon, digits=2):
    a, m = A.median_reached(adam), A.median_reached(muon)
    return f"{a / m:.{digits}f}×" if a and m else "—"


def onsets(fine, d, n, opt, key="every1"):
    """Onsets of the three seeds at one point: key 'every1' (every update) or 'every10' (as logged)."""
    return [run[key] for run in fine[(d, n, opt)]]


def ratio(slow, fast):
    """How many times later the median of `slow` is than the median of `fast`."""
    a, b = A.median_reached(slow), A.median_reached(fast)
    return f"{a / b:.1f}×" if a and b else "—"


def middle(values):
    """Median of the seeds that have a value, or None."""
    got = [v for v in values if v is not None]
    return statistics.median(got) if got else None


def shown(value):
    return "—" if value is None else str(value)


def fine_figure(fine, out):
    fig, axes = plt.subplots(1, len(FINE_POINTS), figsize=(10.4, 3.5), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (d, n) in zip(axes, FINE_POINTS):
        notes = []
        for opt in FINE_OPTIMIZERS:
            for run in fine[(d, n, opt)]:
                rows = run["rows"]
                ax.plot([r["step"] for r in rows], [r["learned_fraction"] for r in rows], color=A.COLOUR[opt],
                        lw=1.2, alpha=0.9, zorder=3)
                if run["every1"] is not None:
                    at = next(r for r in rows if r["step"] == run["every1"])
                    ax.plot([at["step"]], [at["learned_fraction"]], ls="none", marker="o", ms=5, color=A.COLOUR[opt],
                            mec="white", mew=0.8, zorder=4)
            notes.append(f"{A.NAME[opt]}  " + " · ".join("—" if v is None else f"{v:,}" for v in onsets(fine, d, n, opt)))
        ax.axhline(0.5, color=A.MUTED, lw=0.7, ls=(0, (4, 3)), zorder=2)
        # the top-left corner is empty: every curve is still below 0.4 there
        ax.text(0.02, 0.97, "onset at every update\nseeds 10 · 11 · 12\n" + "\n".join(notes), transform=ax.transAxes,
                ha="left", va="top", fontsize=7.4, color=A.INK, linespacing=1.4)
        ax.set_title(f"d = {d}, N = {n}", loc="left", pad=15)
        ax.text(0, 1.015, f"against Adam: Muon {lead(onsets(fine, d, n, 'adam'), onsets(fine, d, n, 'muon'))} sooner, "
                f"SGD {ratio(onsets(fine, d, n, 'sgd'), onsets(fine, d, n, 'adam'))} later (medians)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, color=A.MUTED)
        ax.set_xscale("log")
        ax.set_xlim(10, max(w[1] for w in WINDOWS.values()))
        ax.set_ylim(-0.05, 1.0)
        ax.set_xlabel("update")
        ax.grid(True, axis="y", color=A.GRID_INK, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("learned fraction (every update)")
    fig.text(0.5, -0.04, "Replayed at every update: Adam and Muon over updates 0–300, SGD over 0–2,000.", ha="center",
             fontsize=7.6, color=A.MUTED)
    handles = [plt.Line2D([], [], color=A.COLOUR[o], lw=2) for o in FINE_OPTIMIZERS]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=5, color=A.MUTED, mec="white"),
                plt.Line2D([], [], color=A.MUTED, lw=0.7, ls=(0, (4, 3)))]
    fig.legend(handles, [f"{A.NAME[o]} (3 seeds)" for o in FINE_OPTIMIZERS] + ["onset", "learned fraction 0.5"],
               loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.12), labelcolor=A.INK, fontsize=7.8)
    fig.savefig(out / "fine_onset.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "fine_onset.pdf", bbox_inches="tight")
    plt.close(fig)


def _series(ax, xs, per_point, colour, centre):
    """Median line (broken where `centre` is None) with the range of the seeds that have a value."""
    gap = float("nan")
    ys = [centre(v) for v in per_point]
    if all(y is None for y in ys):
        return ys
    ax.plot(xs, [gap if y is None else y for y in ys], color=colour, marker="o", ms=4.2, mec="white", mew=0.6, lw=1.8,
            zorder=4)
    lo = [min((x for x in v if x is not None), default=None) for v in per_point]
    hi = [max((x for x in v if x is not None), default=None) for v in per_point]
    ax.fill_between(xs, [gap if y is None else a for a, y in zip(lo, ys)], [gap if y is None else b for b, y in zip(hi, ys)],
                    color=colour, alpha=0.14, lw=0, zorder=2)
    return ys


def relative_figure(summary, out):
    fig, grid = plt.subplots(2, 2, figsize=(10.4, 6.4), sharex="col",
                             gridspec_kw={"wspace": 0.22, "hspace": 0.12, "height_ratios": [1.15, 1]})
    for col, (points, which, label) in enumerate(((A.D_AXIS, 0, "input dimension d (context N = 31)"),
                                                  (A.N_AXIS, 1, "context length N (dimension d = 8)"))):
        ticks = [p[which] for p in points]
        top, bottom = grid[0, col], grid[1, col]
        for opt in A.ORDER:
            xs = [x * A.NUDGE[opt] for x in ticks]
            rows = [summary[f"d{d}-N{n}"] for d, n in points]
            ys = _series(top, xs, [r[f"relative_onset_{opt}"] for r in rows], A.COLOUR[opt], A.median_reached)
            at, factor = LABEL_AT[col][opt]
            if at in ticks and ys[ticks.index(at)] is not None:
                top.text(at * A.NUDGE[opt], ys[ticks.index(at)] * factor, A.NAME[opt], color=A.INK, fontsize=7.8,
                         ha="center", va="center")
            never = [x for x, y in zip(xs, ys) if y is None]
            if never:
                top.plot(never, [S.PLAN["steps"] * 2.2] * len(never), ls="none", marker="^", ms=5, color=A.COLOUR[opt],
                         clip_on=False)
            _series(bottom, xs, [r[f"level_{opt}"] for r in rows], A.COLOUR[opt], middle)
        top.set_yscale("log")
        top.set_ylim(8, S.PLAN["steps"] * 4)
        bottom.set_ylim(-0.05, 1.0)
        bottom.axhline(LEARNED, color=A.MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        bottom.set_xscale("log", base=2)
        bottom.set_xticks(ticks)
        bottom.set_xticklabels([str(x) for x in ticks])
        bottom.set_xlabel(label)
        for ax in (top, bottom):
            ax.grid(True, axis="y", color=A.GRID_INK, lw=0.6)
            ax.set_axisbelow(True)
    grid[0, 0].set_ylabel("updates until half of the\nrun's own level (median of 3)")
    grid[1, 0].set_ylabel("level: learned fraction over\nthe last 1,000 updates")
    grid[0, 0].set_title("Relative onset against dimension", loc="left")
    grid[0, 1].set_title("Relative onset against context length", loc="left")
    handles = [plt.Line2D([], [], color=A.COLOUR[o], lw=2, marker="o", ms=4) for o in A.ORDER]
    handles += [plt.Line2D([], [], ls="none", marker="^", color=A.MUTED, ms=5),
                plt.Line2D([], [], color=A.MUTED, lw=0.7, ls=(0, (2, 2)))]
    fig.legend(handles, [f"{A.NAME[o]} (tuned, every 10 updates)" for o in A.ORDER]
               + [f"did not learn (level below {LEARNED})", f"level {LEARNED}"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), labelcolor=A.INK, fontsize=7.8)
    fig.savefig(out / "relative_onset.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "relative_onset.pdf", bbox_inches="tight")
    plt.close(fig)


def analyse(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    fine, summary = fine_results(), relative_results()
    seeds = ", ".join(str(s) for s in S.PLAN["seeds"])
    lines = ["## 1. Onset at every update where Adam and Muon are one evaluation apart", "",
             "Each run replayed at every update (Adam and Muon over updates 0-300, SGD over 0-2,000); every replay "
             "reproduces the run's logged evaluations exactly. Onset: the first of two consecutive evaluations with "
             "learned fraction >= 0.5.", "",
             f"| d | N | optimizer | every 10 updates (seeds {seeds}) | every update (seeds {seeds}) | median, every update |",
             "|---|---|---|---|---|---|"]
    show = lambda vs: ", ".join(shown(v) for v in vs)
    for d, n in FINE_POINTS:
        for opt in FINE_OPTIMIZERS:
            runs = fine[(d, n, opt)]
            lines.append(f"| {d} | {n} | {A.NAME[opt]} | {show(r['every10'] for r in runs)} | "
                         f"{show(r['every1'] for r in runs)} | {shown(A.median_reached([r['every1'] for r in runs]))} |")
    lines += [""] + [f"At ({d}, {n}): Muon lead every 10 updates "
                     f"{lead(onsets(fine, d, n, 'adam', 'every10'), onsets(fine, d, n, 'muon', 'every10'))}, every update "
                     f"{lead(onsets(fine, d, n, 'adam'), onsets(fine, d, n, 'muon'))}. At every update SGD reaches onset "
                     f"{ratio(onsets(fine, d, n, 'sgd'), onsets(fine, d, n, 'adam'))} later than Adam and "
                     f"{ratio(onsets(fine, d, n, 'sgd'), onsets(fine, d, n, 'muon'))} later than Muon." for d, n in FINE_POINTS]
    lines += ["", "## 2. Onset relative to each run's own level", "",
              f"Level: median learned fraction over the last {LEVEL_TAIL:,} updates. Relative onset: the first of two "
              f"consecutive evaluations (every 10 updates) at or above half the level. Runs with a level below {LEARNED} "
              "did not learn and have no relative onset. Medians over 3 seeds; a median counts only if 2 of 3 seeds have "
              "a value.", "",
              "| d | N | N/d | level Adam | level Muon | level SGD | relative onset Adam | relative onset Muon | "
              "relative onset SGD | Muon lead |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(summary.values(), key=lambda r: (r["d"] != 8, r["d"], r["N"]))
    for r in order:
        levels = " | ".join(f"{middle(r[f'level_{o}']):.2f}" for o in A.ORDER)
        cells = " | ".join(A.describe(r[f"relative_onset_{o}"]).replace("not reached", "did not learn") for o in A.ORDER)
        lines.append(f"| {r['d']} | {r['N']} | {r['N'] / r['d']:.2g} | {levels} | {cells} | "
                     f"{lead(r['relative_onset_adam'], r['relative_onset_muon'], digits=1)} |")
    fine_figure(fine, out)
    relative_figure(summary, out)
    record = dict(fine={f"d{d}-N{n}-{opt}": [{k: v for k, v in run.items() if k != "rows"} for run in runs]
                        for (d, n, opt), runs in fine.items()},
                  relative=summary, definitions=dict(windows=WINDOWS, level_tail=LEVEL_TAIL, learned=LEARNED))
    (out / "followup_summary.md").write_text("\n".join(lines) + "\n")
    (out / "followup_summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "replays":
        chosen = tuple(sys.argv[2:]) or FINE_OPTIMIZERS
        if not set(chosen) <= set(FINE_OPTIMIZERS):
            raise SystemExit(f"optimizers must be among {FINE_OPTIMIZERS}")
        replays(chosen)
    elif command == "analyse":
        analyse()
    else:
        raise SystemExit("usage: python -m icl.softmax_conditioning.scaling_followup replays|analyse")
