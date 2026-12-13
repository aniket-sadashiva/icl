"""Analysis of the final-revision runs (../PROTOCOL.md). Reads run folders, writes results/analysis/* and figures/*.

  python analyze.py e3select     E3: d = 64 learning-rate scan table, selections (criteria A and B), bracketing check
  python analyze.py sweeps       E2/E8: three-seed d and N sweeps, relative and shared-threshold onsets, figures
  python analyze.py hybrid       E4: Adam with Muon's read-in/read-out settings vs the Adam and Muon runs
  python analyze.py fig5         E6: per-seed direction times, traces of directions 13 and 14 at kappa = 100
Definitions are the paper's (export_scaling_data.py, batch_analysis.onset, batchgrid.score, floor_relative_onset.py).
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
STUDY = Path("/scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax")
SEED10 = Path("/scratch/aniketsadashiva/tmp/scaling-d20n40/results-72k")
GPU = CAMPAIGN / "results" / "gpu"
BRACKET = STUDY / "artifacts" / "softmax-batch-bracket"
HYB = CAMPAIGN / "results" / "cpu-hybrid"
CPU = CAMPAIGN / "results" / "cpu-sweeps"          # DEVIATIONS.md 16:30: runs the GPU queue could not finish
OUT = CAMPAIGN / "results" / "analysis"
FIG = CAMPAIGN / "figures"
B = 64
LEVEL_WINDOW = 128_000                 # prompts: the last 2,000 updates at batch 64
SCORE_WINDOW = 256_000                 # prompts: the first 4,000 updates (the paper's tuning criterion)
THRESHOLDS = (0.1, 0.2, 0.3, 0.4)
PRIMARY = 0.2
ORIGINAL = {"adam": 3e-4, "muon": 0.03, "sgd": 0.01}
LADDER = {"adam": [3e-06, 1e-05, 3e-05, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 6e-3, 0.01, 0.03],
          "muon": [3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.4, 1.0],
          "sgd": [3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}
POINTS = [("d", d, 40) for d in (4, 8, 16, 20, 32, 64)] + [("N", 20, n) for n in (10, 20, 40, 80, 160)]
OPTS = ("muon", "adam", "sgd")
NAME = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
COLOUR = {"sgd": "#440154", "adam": "#31688e", "muon": "#35b779"}
MARKER = {"adam": "s", "muon": "^", "sgd": "o"}
ID = re.compile(r"d(\d+)-N(\d+)-([a-z]+)-lr([0-9.]+(?:e-?[0-9]+)?)(.*)-B(\d+)-s(\d+)-steps(\d+)$")


# ---- shared measurements ------------------------------------------------------------------------------------------

def rows_of(folder):
    path = Path(folder) / "metrics.jsonl"
    return [r for r in map(json.loads, path.open()) if "learned_fraction" in r]


def first_two(rows, ok):
    return next((a["examples"] for a, b in zip(rows, rows[1:]) if ok(a) and ok(b)), None)


def level(rows):
    end = rows[-1]["examples"]
    return statistics.median(r["learned_fraction"] for r in rows if r["examples"] >= end - LEVEL_WINDOW)


def relative_onset(rows):
    lev = level(rows)
    if lev < 0.05:
        return None, lev
    return first_two(rows, lambda r: r["learned_fraction"] >= lev / 2), lev


def absolute_onset(rows, threshold):
    return first_two(rows, lambda r: r["learned_fraction"] >= threshold)


def early_score(rows):
    """batchgrid.score: learned fraction averaged over the first 256,000 prompts (trapezoid)."""
    rows = [r for r in rows if r["examples"] <= SCORE_WINDOW]
    if len(rows) < 2 or rows[0]["examples"] != 0 or rows[-1]["examples"] != SCORE_WINDOW:
        return None
    area = sum((b["examples"] - a["examples"]) * (a["learned_fraction"] + b["learned_fraction"]) / 2
               for a, b in zip(rows, rows[1:]))
    return area / SCORE_WINDOW


def whole_run_score(folder):
    """Learned fraction averaged over the whole run (trapezoid), the paper's tuning rule for SGD at kappa = 1."""
    rows = rows_of(folder)
    area = sum((b["examples"] - a["examples"]) * (a["learned_fraction"] + b["learned_fraction"]) / 2
               for a, b in zip(rows, rows[1:]))
    return area / rows[-1]["examples"]


def upd(prompts):
    return None if prompts is None else prompts / B


def summary(values, need=2):
    """Median and range of the values that are not None; median only if at least `need` of them exist."""
    got = [v for v in values if v is not None]
    if len(got) < need:
        return dict(median=None, low=min(got) if got else None, high=max(got) if got else None, reached=len(got),
                    of=len(values))
    return dict(median=statistics.median(got), low=min(got), high=max(got), reached=len(got), of=len(values))


def runs_in(root):
    """id -> (parsed fields, outcome record, run folder) for every outcome under root."""
    out = {}
    for path in sorted((Path(root) / "outcomes").glob("d*-N*.json")):
        m = ID.match(path.stem)
        if not m:
            continue
        record = json.loads(path.read_text())
        out[path.stem] = (dict(d=int(m[1]), N=int(m[2]), opt=m[3], lr=float(m[4]), seed=int(m[7]),
                               steps=int(m[8]), device="cpu" if record.get("device") == "cpu" else "gpu",
                               folder=str(Path(root) / "runs" / path.stem)), record, Path(root) / "runs" / path.stem)
    return out


def measure(fields, record, folder):
    status = record.get("status")
    row = dict(fields, status=status)
    if status != "completed":
        return row
    rows = rows_of(folder)
    on, lev = relative_onset(rows)
    row.update(level=lev, relative=upd(on), early=early_score(rows),
               absolute={str(t): upd(absolute_onset(rows, t)) for t in THRESHOLDS},
               final=rows[-1]["learned_fraction"], evaluations=len(rows))
    return row


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=str))


def fmt(v, digits=0):
    if v is None:
        return "-"
    return f"{v:,.{digits}f}"


# ---- E3: learning-rate scan at d = 64 ----------------------------------------------------------------------------

def e3select():
    runs = {**runs_in(GPU), **runs_in(CPU)}
    scan = [dict(measure(f, r, p), id=k) for k, (f, r, p) in runs.items() if f["seed"] == 501 and f["d"] == 64]
    selected, extend, lines = {}, [], ["# E3: learning-rate scan at d = 64 (seed 501, 72,000 updates)", "",
             "A = learned fraction averaged over the first 4,000 updates (the paper's tuning rule); B = level (median "
             "learned fraction over the last 2,000 updates). Onsets in updates.", "",
             "| optimizer | lr | status | A | B (level) | relative onset | onset LF 0.2 | LF 0.3 | LF 0.4 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for opt in OPTS:
        mine = sorted((s for s in scan if s["opt"] == opt), key=lambda s: s["lr"])
        for s in mine:
            a = s.get("absolute", {})
            lines.append(f"| {NAME[opt]} | {s['lr']:g} | {s['status']} | {fmt(s.get('early'), 3)} | "
                         f"{fmt(s.get('level'), 3)} | {fmt(s.get('relative'))} | {fmt(a.get('0.2'))} | "
                         f"{fmt(a.get('0.3'))} | {fmt(a.get('0.4'))} |")
        ok = [s for s in mine if s["status"] == "completed"]
        if not ok:
            continue
        picks = {}
        if opt == "sgd":                    # DEVIATIONS.md 2026-12-11: the paper's rule for late-learning SGD = whole run
            for s in ok:
                s["early_256k"] = s["early"]
                s["early"] = whole_run_score(s["folder"])
        for crit, key in (("A", "early"), ("B", "level")):
            best = max(ok, key=lambda s: (s[key], -s["lr"]))
            picks[crit] = best["lr"]
            tried = [s["lr"] for s in mine]
            ladder = LADDER[opt]
            i = min(range(len(ladder)), key=lambda k: abs(math.log(ladder[k] / best["lr"])))
            if best["lr"] == max(tried) and i + 1 < len(ladder):
                extend.append(dict(opt=opt, criterion=crit, lr=ladder[i + 1], reason="best at the top of the window"))
            if best["lr"] == min(tried) and i > 0:
                extend.append(dict(opt=opt, criterion=crit, lr=ladder[i - 1], reason="best at the bottom of the window"))
        selected[opt] = picks
    unique_ext = sorted({(e["opt"], e["lr"]) for e in extend})
    windows = {"adam": [3e-5, 1e-4, 3e-4, 1e-3, 3e-3], "muon": [0.003, 0.01, 0.03, 0.1, 0.2],
               "sgd": [0.001, 0.003, 0.01, 0.03, 0.1]}                  # gpu_runs.E3_WINDOWS
    missing = sorted({(o, lr) for o, w in windows.items() for lr in w} - {(s["opt"], s["lr"]) for s in scan})
    unique_ext = [e for e in unique_ext if e not in {(s["opt"], s["lr"]) for s in scan}]
    lines += ["", f"Selections: {json.dumps(selected)}", f"Extensions needed: {unique_ext or 'none'}",
              f"Scan runs without an outcome yet: {missing or 'none'}"]
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "e3_scan.md").write_text("\n".join(lines) + "\n")
    write("e3_scan.json", dict(scan=scan, selected=selected, extend=extend))
    if not unique_ext and not missing:
        (CAMPAIGN / "results" / "e3").mkdir(parents=True, exist_ok=True)
        (CAMPAIGN / "results" / "e3" / "selection.json").write_text(json.dumps(dict(
            selected=selected, rule="PROTOCOL.md E3: A = paper's early rule, B = level; ties to the lower rate"), indent=1))
    print("\n".join(lines))


# ---- E2 / E8: three-seed sweeps -------------------------------------------------------------------------------

def run_id(opt, lr, d, n, seed):
    extras = {"muon": "-m0.2-aux1e-05", "adam": "-b1_0.6-b2_0.9999", "sgd": "-m0.95"}[opt]
    return f"d{d}-N{n}-{opt}-lr{lr:g}{extras}-B64-s{seed}-steps72000"


def sweep_rows():
    """Original-setting runs of the three-seed sweeps (DEVIATIONS.md 16:30): a (point, seed) group comes from the GPU if
    all three optimizers finished there (seed 10: the Dec 7 sweep), otherwise from the CPU, where whole groups ran."""
    gpu, cpu = {**runs_in(SEED10), **runs_in(GPU)}, runs_in(CPU)
    table = []
    for d, n in sorted({(d, n) for _, d, n in POINTS}):
        for seed in (10, 11, 12):
            ids = [run_id(o, ORIGINAL[o], d, n, seed) for o in OPTS]
            if all(i in gpu and gpu[i][1].get("status") in ("completed", "diverged") for i in ids):
                src = gpu
            elif all(i in cpu for i in ids):
                src = cpu
            else:
                continue                                                  # group not finished on either device
            for i in ids:
                f, r, p = src[i]
                table.append(measure(f, r, p))
    return table


def sweeps():
    table = sweep_rows()
    write("sweep_runs.json", table)
    points, lines = [], ["# E2: dimension and context-length sweeps, seeds 10-12 (72,000 updates, batch 64, kappa = 1)",
                         "", "Onsets in updates, median [range] over seeds; a median needs 2 of 3 seeds. 'level' = median "
                         "learned fraction over the last 2,000 updates. Original settings (tuned at d = 20) unless "
                         "the lr column says otherwise.", ""]
    head = ("| axis | value | optimizer | lr | seeds | level | relative onset | onset at LF 0.1 | LF 0.2 | LF 0.3 | LF 0.4 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines.append(head)
    lrs = sorted({(r["opt"], r["lr"]) for r in table})
    for axis, d, n in POINTS:
        for opt in OPTS:
            for lr in sorted(l for o, l in lrs if o == opt):
                seeds = sorted((r for r in table if r["d"] == d and r["N"] == n and r["opt"] == opt and r["lr"] == lr),
                               key=lambda r: r["seed"])
                if not seeds or (lr != ORIGINAL[opt] and not (d == 64 and n == 40)):
                    continue
                if lr != ORIGINAL[opt] and axis == "N":
                    continue
                done = [r for r in seeds if r["status"] == "completed"]
                pt = dict(axis=axis, d=d, N=n, opt=opt, lr=lr, seeds=[r["seed"] for r in seeds],
                          status=[r["status"] for r in seeds],
                          level=summary([r.get("level") for r in seeds], need=1),
                          relative=summary([r.get("relative") for r in seeds]),
                          absolute={str(t): summary([r.get("absolute", {}).get(str(t)) for r in seeds])
                                    for t in THRESHOLDS})
                points.append(pt)
                cell = lambda s: (f"{fmt(s['median'])} [{fmt(s['low'])}-{fmt(s['high'])}]" if s["median"] is not None
                                  else (f"{s['reached']}/{s['of']} reached" if s["reached"] else "not reached"))
                lev = pt["level"]
                pt["devices"] = [r["device"] for r in seeds]
                lines.append(f"| {axis} | {d if axis == 'd' else n} | {NAME[opt]} | {lr:g} | "
                             f"{len(seeds)} ({len(done)} ok; {','.join(r['device'] for r in seeds)}) | {fmt(lev['median'], 3)} [{fmt(lev['low'], 3)}-{fmt(lev['high'], 3)}] | "
                             f"{cell(pt['relative'])} | " + " | ".join(cell(pt['absolute'][str(t)]) for t in THRESHOLDS) + " |")
    # paired comparisons (same seed, original settings): who reaches each target first
    pairs, plines = [], ["", "## Paired Adam vs Muon (same seed, original settings)", "",
                         "| axis | value | target | Muon first | Adam first | tie | neither / one only |", "|---|---|---|---|---|---|---|"]
    for axis, d, n in POINTS:
        for target in ["relative"] + [str(t) for t in THRESHOLDS]:
            tally = dict(muon=0, adam=0, tie=0, other=0)
            for seed in (10, 11, 12):
                get = lambda o: next((r for r in table if r["d"] == d and r["N"] == n and r["opt"] == o and
                                      r["lr"] == ORIGINAL[o] and r["seed"] == seed), None)
                m, a = get("muon"), get("adam")
                if m is None or a is None:
                    continue
                mv = m.get("relative") if target == "relative" else m.get("absolute", {}).get(target)
                av = a.get("relative") if target == "relative" else a.get("absolute", {}).get(target)
                if mv is None or av is None:
                    tally["other"] += 1
                elif mv < av:
                    tally["muon"] += 1
                elif av < mv:
                    tally["adam"] += 1
                else:
                    tally["tie"] += 1
            pairs.append(dict(axis=axis, d=d, N=n, target=target, **tally))
            plines.append(f"| {axis} | {d if axis == 'd' else n} | {target} | {tally['muon']} | {tally['adam']} | "
                          f"{tally['tie']} | {tally['other']} |")
    # SGD context-length check (R1): fit A / kappa_N vs a constant on three-seed medians at N >= 2d
    sgd = {p["N"]: p["relative"]["median"] for p in points if p["axis"] == "N" and p["opt"] == "sgd"}
    sgd[40] = next(p["relative"]["median"] for p in points if p["axis"] == "d" and p["d"] == 20 and p["opt"] == "sgd")
    ns = [n for n in (40, 80, 160) if sgd.get(n)]
    ys = np.array([sgd[n] for n in ns]); shape = np.array([((n + 1) / n) ** 2 for n in ns])
    amp = float(np.exp(np.mean(np.log(ys) - np.log(shape)))); const = float(np.exp(np.mean(np.log(ys))))
    check = dict(N=ns, onsets=ys.tolist(), fit_residuals=[float(y / (amp * s) - 1) for y, s in zip(ys, shape)],
                 constant_residuals=[float(y / const - 1) for y in ys])
    plines += ["", "## SGD context-length check (three-seed medians, N >= 2d)", "", json.dumps(check)]
    write("sweep_points.json", dict(points=points, pairs=pairs, sgd_context_check=check))
    (OUT / "sweeps.md").write_text("\n".join(lines + plines) + "\n")
    print("\n".join(lines + plines))
    figures(points)


def figures(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    FIG.mkdir(parents=True, exist_ok=True)

    def panel(ax, axis, key, fit):
        ticks = sorted({p["d"] if axis == "d" else p["N"] for p in points if p["axis"] == axis})
        handles = []
        for opt in ("adam", "muon", "sgd"):
            pts = sorted((p for p in points if p["axis"] == axis and p["opt"] == opt and p["lr"] == ORIGINAL[opt]),
                         key=lambda p: p["d"] if axis == "d" else p["N"])
            xs, med, lo, hi, hollow = [], [], [], [], []
            for p in pts:
                s = p["relative"] if key == "relative" else (p["level"] if key == "level" else p["absolute"][key])
                if s["median"] is None:
                    continue
                xs.append(p["d"] if axis == "d" else p["N"]); med.append(s["median"]); lo.append(s["low"]); hi.append(s["high"])
            xs, med, lo, hi = map(np.array, (xs, med, lo, hi))
            if len(xs) == 0:
                continue
            h = ax.errorbar(xs, med, yerr=[med - lo, hi - med], marker=MARKER[opt], ms=4, lw=.9, capsize=2,
                            color=COLOUR[opt], label=NAME[opt], zorder=3)
            handles.append(h)
            if fit and opt == "sgd":
                shape = np.sqrt if axis == "d" else (lambda n: ((n + 1) / n) ** 2)
                use = xs <= 40 if axis == "d" else xs >= 20
                amp = np.exp(np.mean(np.log(med[use]) - np.log(shape(xs[use]))))
                grid = np.geomspace(xs.min(), xs.max(), 200)
                f, = ax.plot(grid, amp * shape(grid), color=COLOUR[opt], lw=.7, ls=(0, (4, 3)),
                             label=r"SGD fit: $m^*=A\sqrt{d}$" if axis == "d" else r"SGD fit: $m^*=A/\kappa_N$", zorder=1)
                handles.append(f)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.17, ticks[-1] * 1.17)
        if key != "level":
            ax.set_yscale("log")
        ax.set_xlabel(r"input dimension $d$" if axis == "d" else r"training context length $N$")
        return handles

    for axis, stem, title in (("d", "scaling_dim_onset_3seeds", r"$N = 40$"), ("N", "scaling_context_onset_3seeds", r"$d = 20$")):
        fig, ax = plt.subplots(figsize=(4.10, 2.32))
        fig.subplots_adjust(left=.16, right=.97, bottom=.20, top=.77)
        handles = panel(ax, axis, "relative", fit=True)
        ax.set_ylabel(r"Onset $m^*$ (updates)")
        ax.set_title(title, loc="left", fontsize=8)
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.6,
                   handletextpad=.4, columnspacing=.9)
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{stem}.{ext}", dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.2))
    for col, axis in enumerate(("d", "N")):
        h = panel(axes[0, col], axis, str(PRIMARY), fit=False)
        axes[0, col].set_ylabel(rf"updates to LF $\geq$ {PRIMARY}" if col == 0 else "")
        panel(axes[1, col], axis, "level", fit=False)
        axes[1, col].set_ylabel("final learned fraction" if col == 0 else "")
        axes[0, col].set_title(r"$N = 40$" if axis == "d" else r"$d = 20$", loc="left", fontsize=8)
    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=COLOUR[o], marker=MARKER[o], ms=4, lw=.9, label=NAME[o]) for o in ("adam", "muon", "sgd")]
    fig.legend(handles=proxies, loc="upper center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"scaling_shared_threshold_and_level.{ext}", dpi=300)
    plt.close(fig)


# ---- E4: read-in/read-out control ---------------------------------------------------------------------------------

def floor_of(kappa, d=20, n=40):
    lam = float(kappa) ** (-np.arange(d) / (d - 1)); lam = lam * d / lam.sum()
    return (d + lam) / ((n + 1) * lam + d)


def direction_times(rows, kappa, frac=.5, cutoff=.7):
    """floor_relative_onset.py: per timed direction, updates to close `frac` of the gap from err_0 to the floor."""
    rows = [r for r in rows if r.get("direction_error")]
    x = np.array([r["examples"] for r in rows], float) / B
    e = np.array([[np.nan if v is None else v for v in r["direction_error"]] for r in rows], float)
    fl = floor_of(kappa)
    out = {}
    for j in range(e.shape[1]):
        if fl[j] > cutoff:
            continue
        level_j = e[0, j] - frac * (e[0, j] - fl[j])
        h = e[:, j] <= level_j
        out[j + 1] = next((float(x[i]) for i in range(len(x) - 1) if h[i] and h[i + 1]), None)
    return out


def bracket_id(kappa, opt, seed):
    return {("adam", 1): f"k1-adam-lr0.0003-b1_0.6-b2_0.9999-B64-s{seed}",
            ("adam", 10): f"k10-adam-lr0.0003-b1_0.6-b2_0.99999-B64-s{seed}",
            ("adam", 100): f"k100-adam-lr0.0003-b1_0.8-b2_0.999999-B64-s{seed}",
            ("muon", 1): f"k1-muon-lr0.03-m0.2-aux1e-05-B64-s{seed}",
            ("muon", 10): f"k10-muon-lr0.03-m0.2-aux0.0001-B64-s{seed}",
            ("muon", 100): f"k100-muon-lr0.03-m0.6-aux0.0001-B64-s{seed}"}[(opt, kappa)]


def hybrid():
    reference = json.loads((BRACKET / "matched_batch_data.json").read_text())["columns"]
    result, lines = {}, ["# E4: Adam with Muon's read-in/read-out settings (batch 64, d = 20, N = 40, seeds 601-603)", "",
                         "Onset = first of two evaluations with LF >= 0.5, in updates. 'weakest timed direction' = "
                         "updates to close half the gap to the reference floor (Fig. 5's measure).", "",
                         "| kappa | arm | onset per seed | median | final LF median | weakest timed direction (median) |",
                         "|---|---|---|---|---|---|"]
    for kappa in (1, 10, 100):
        arms = {}
        for arm in ("adam", "hybrid", "muon"):
            ons, finals, weakest = [], [], []
            for seed in (601, 602, 603):
                if arm == "hybrid":
                    hits = sorted((HYB / "runs").glob(f"k{kappa}-adamhyb-*-s{seed}-auxlr*-auxb0.9_0.95"))
                    assert len(hits) == 1, (kappa, seed, hits)
                    folder = hits[0]
                    status = json.loads((HYB / "outcomes" / f"{folder.name}.json").read_text())["status"]
                    assert status == "completed", folder.name
                else:
                    folder = BRACKET / "runs" / bracket_id(kappa, arm, seed)
                rows = rows_of(folder)
                on = first_two(rows, lambda r: r["learned_fraction"] >= .5)
                if arm != "hybrid":                                   # must reproduce the paper's numbers
                    ref = next(c for c in reference[f"k{kappa}-{arm}-B64"]["confirm"] if c["seed"] == seed)
                    assert ref["onset"] == on, (kappa, arm, seed, ref["onset"], on)
                ons.append(upd(on)); finals.append(rows[-1]["learned_fraction"])
                times = direction_times(rows, kappa)
                weakest.append(times[max(times)] if times else None)
            arms[arm] = dict(onsets=ons, onset=summary(ons), final=statistics.median(finals),
                             weakest_direction=max(direction_times(rows, kappa)), weakest=summary(weakest))
            w = arms[arm]["weakest"]
            lines.append(f"| {kappa} | {arm} | {', '.join(fmt(v) for v in ons)} | {fmt(arms[arm]['onset']['median'])} | "
                         f"{arms[arm]['final']:.3f} | j={arms[arm]['weakest_direction']}: {fmt(w['median'])} |")
        a, h, m = (arms[k]["onset"]["median"] for k in ("adam", "hybrid", "muon"))
        verdict = ("nearer Adam: the read-in/read-out settings do not explain Muon's lead" if abs(h - a) < abs(h - m)
                   else "nearer Muon: the read-in/read-out settings explain much of Muon's lead")
        arms["verdict"] = verdict
        result[kappa] = arms
        lines.append(f"| {kappa} | rule | control median {fmt(h)} vs Adam {fmt(a)} / Muon {fmt(m)} | {verdict} | | |")
    write("hybrid.json", result)
    (OUT / "hybrid.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---- E6: Figure 5 checks ------------------------------------------------------------------------------------------

def fig5():
    data = json.loads((STUDY / "artifacts/softmax-batch-bracket/poster_b64_directions.json").read_text())
    runs = list(data["runs"].values())
    lines = ["# E6: Figure 5 per seed (batch 64, seeds 601-603)", "",
             "Updates to close half the gap to the linear-attention reference floor; directions with floor > 0.7 not timed.", ""]
    per_seed = {}
    for kappa in (1, 10, 100):
        lines += [f"## kappa = {kappa}", "", "| j | " + " | ".join(f"Adam s{s}" for s in (601, 602, 603)) + " | " +
                  " | ".join(f"Muon s{s}" for s in (601, 602, 603)) + " | Adam/Muon per seed |", "|---" * 8 + "|"]
        t = {}
        for r in runs:
            if r["kappa"] != kappa:
                continue
            rows = [dict(examples=x, direction_error=e) for x, e in zip(r["examples"], r["direction_error"])]
            t[(r["optimizer"], r["seed"])] = direction_times(rows, kappa)
        per_seed[kappa] = {f"{o}-{s}": v for (o, s), v in t.items()}
        js = sorted(next(iter(t.values())))
        for j in js:
            a = [t[("adam", s)].get(j) for s in (601, 602, 603)]
            m = [t[("muon", s)].get(j) for s in (601, 602, 603)]
            ratio = [f"{x / y:.2f}" if x and y else "-" for x, y in zip(a, m)]
            lines.append(f"| {j} | " + " | ".join(fmt(v) for v in a) + " | " + " | ".join(fmt(v) for v in m) +
                         f" | {', '.join(ratio)} |")
        lines.append("")
    write("fig5_per_seed.json", per_seed)
    (OUT / "fig5_per_seed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    # traces of directions 13 and 14 at kappa = 100 (13 is timed, 14 is just past the cutoff)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.spines.top": False, "axes.spines.right": False})
    fl = floor_of(100)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3), sharey=True)
    for ax, j in zip(axes, (13, 14)):
        for r in runs:
            if r["kappa"] != 100:
                continue
            x = np.array(r["examples"], float) / B
            e = np.array([np.nan if v[j - 1] is None else v[j - 1] for v in r["direction_error"]])
            ax.plot(x[1:], e[1:], color=COLOUR[r["optimizer"]], lw=.8, alpha=.8,
                    label=NAME[r["optimizer"]] if r["seed"] == 601 else None)
        e0 = statistics.median(np.array(r["direction_error"][0], float)[j - 1] for r in runs if r["kappa"] == 100)
        ax.axhline(fl[j - 1], color="#444444", lw=.8, ls=(0, (4, 3)), label="reference floor")
        ax.axhline(e0 - .5 * (e0 - fl[j - 1]), color="#999999", lw=.8, ls=":", label="half-gap level")
        ax.set_xscale("log")
        ax.set_title(rf"$\kappa=100$, direction {j} (floor {fl[j - 1]:.3f}" + (", timed)" if fl[j - 1] <= .7 else ", excluded)"),
                     loc="left", fontsize=8)
        ax.set_xlabel("updates")
    axes[0].set_ylabel(r"err$_j$")
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig5_directions_13_14.{ext}", dpi=300)
    plt.close(fig)


# ---- E5: cost to onset ---------------------------------------------------------------------------------------------

def cost():
    """Per-update time and operations (results/timing/*.json) times onset updates: Table 4's batch-64 onsets (kappa
    sweep, three seeds) and the d sweep's relative onsets (three-seed medians, if sweep_points.json exists)."""
    timing = {}
    for path in sorted((CAMPAIGN / "results" / "timing").glob("*.json")):
        t = json.loads(path.read_text())
        for r in t["results"]:
            timing[(path.stem, r["d"], r["optimizer"])] = r
    columns = json.loads((BRACKET / "matched_batch_data.json").read_text())["columns"]
    lines = ["# E5: cost per update and cost to onset", "", "Per-update time: median of 3 repeats (training step only). "
             "Operations: matrix-product FLOPs per update (forward+backward + optimizer step).", "",
             "| measurement | d | optimizer | ms/update | GFLOP/update | relative to Adam (time, FLOP) |", "|---|---|---|---|---|---|"]
    for (src, d, opt), r in sorted(timing.items()):
        a = timing.get((src, d, "adam"))
        g = (r["flops_forward_backward"] + r["flops_optimizer_step"]) / 1e9
        ga = (a["flops_forward_backward"] + a["flops_optimizer_step"]) / 1e9 if a else None
        lines.append(f"| {src} | {d} | {NAME[opt]} | {r['ms_per_update']:.2f} | {g:.2f} | "
                     f"{r['ms_per_update'] / a['ms_per_update']:.2f}, {g / ga:.2f} |" if a else "")
    lines += ["", "## Cost to onset, kappa sweep (d = 20, batch 64; onset = LF >= 0.5, median of seeds 601-603)", "",
              "| kappa | optimizer | onset (updates) | " + " | ".join(f"time to onset, {src} (s)" for src in sorted({k[0] for k in timing}))
              + " | GFLOP to onset | Adam / this (updates, " + ", ".join(sorted({k[0] for k in timing})) + ", FLOP) |",
              "|---|---|---|" + "---|" * (len({k[0] for k in timing}) + 2)]
    srcs = sorted({k[0] for k in timing})
    out = {}
    for kappa in (1, 10, 100):
        on = {}
        for opt in OPTS:
            ons = [upd(c["onset"]) for c in columns[f"k{kappa}-{opt}-B64"]["confirm"]]
            on[opt] = statistics.median(v for v in ons if v is not None)
        for opt in OPTS:
            row = dict(onset=on[opt])
            times = []
            for src in srcs:
                t = timing.get((src, 20, opt))
                times.append(on[opt] * t["ms_per_update"] / 1000 if t else None)
                row[f"seconds_{src}"] = times[-1]
            t = timing.get((srcs[0], 20, opt)) if srcs else None
            gflop = on[opt] * (t["flops_forward_backward"] + t["flops_optimizer_step"]) / 1e9 if t else None
            row["gflop"] = gflop
            ta = {src: timing.get((src, 20, "adam")) for src in srcs}
            rel = [f"{on['adam'] / on[opt]:.2f}"]
            for src in srcs:
                tt = timing.get((src, 20, opt))
                rel.append(f"{(on['adam'] * ta[src]['ms_per_update']) / (on[opt] * tt['ms_per_update']):.2f}" if tt and ta[src] else "-")
            if t and ta.get(srcs[0]):
                fa = on["adam"] * (ta[srcs[0]]["flops_forward_backward"] + ta[srcs[0]]["flops_optimizer_step"]) / 1e9
                rel.append(f"{fa / gflop:.2f}")
            out[f"k{kappa}-{opt}"] = row
            lines.append(f"| {kappa} | {NAME[opt]} | {fmt(on[opt])} | " + " | ".join(fmt(x, 1) for x in times) +
                         f" | {fmt(gflop, 0)} | {', '.join(rel)} |")
    sp = OUT / "sweep_points.json"
    if sp.exists():
        pts = json.loads(sp.read_text())["points"]
        lines += ["", "## Cost to onset, d sweep (N = 40, relative onset, three-seed medians, original settings)", "",
                  "| d | optimizer | onset (updates) | " + " | ".join(f"time, {src} (s)" for src in srcs) + " | GFLOP | Adam / this (updates, time per measurement, FLOP) |",
                  "|---|---|---|" + "---|" * (len(srcs) + 2)]
        for dd in (20, 64):
            on = {p["opt"]: p["relative"]["median"] for p in pts if p["axis"] == "d" and p["d"] == dd and p["lr"] == ORIGINAL[p["opt"]]}
            for opt in OPTS:
                if on.get(opt) is None:
                    continue
                times, rel = [], [f"{on['adam'] / on[opt]:.2f}"]
                for src in srcs:
                    t, ta = timing.get((src, dd, opt)), timing.get((src, dd, "adam"))
                    times.append(on[opt] * t["ms_per_update"] / 1000 if t else None)
                    rel.append(f"{(on['adam'] * ta['ms_per_update']) / (on[opt] * t['ms_per_update']):.2f}" if t and ta else "-")
                t, ta = timing.get((srcs[0], dd, opt)), timing.get((srcs[0], dd, "adam"))
                g = on[opt] * (t["flops_forward_backward"] + t["flops_optimizer_step"]) / 1e9
                ga = on["adam"] * (ta["flops_forward_backward"] + ta["flops_optimizer_step"]) / 1e9
                rel.append(f"{ga / g:.2f}")
                lines.append(f"| {dd} | {NAME[opt]} | {fmt(on[opt])} | " + " | ".join(fmt(x, 1) for x in times) +
                             f" | {fmt(g)} | {', '.join(rel)} |")
    write("cost.json", dict(timing={f"{k[0]}-d{k[1]}-{k[2]}": v for k, v in timing.items()}, kappa_sweep=out))
    (OUT / "cost.md").write_text("\n".join(l for l in lines if l is not None) + "\n")
    print("\n".join(lines))


# ---- E3 confirmation: d = 64 learning-rate comparison (CPU block, seeds 10-12) ------------------------------------

def e3table():
    cpu, gpu = runs_in(CPU), runs_in(GPU)
    scan = json.loads((OUT / "e3_scan.json").read_text())
    pick = scan["selected"]
    rates = {"adam": [3e-4, 1e-4, 3e-5], "muon": [0.03, 0.01, 0.001], "sgd": [0.01, 0.003]}
    if pick["muon"]["B"] not in rates["muon"]:
        rates["muon"].append(pick["muon"]["B"])
    measured, lines = {}, ["# E3 confirmation: learning rates at d = 64 (N = 40, batch 64, 72,000 updates), seeds 10-12, all on CPU",
                           "", f"Selections on the tuning seed (results/analysis/e3_scan.md): {json.dumps(pick)}.",
                           "Onsets in updates, median [range]; level = median LF over the last 2,000 updates.", "",
                           "| optimizer | lr | role | level | relative onset | LF 0.2 | LF 0.3 | LF 0.4 |", "|---|---|---|---|---|---|---|---|"]
    def roles(opt, lr):
        r = []
        if lr == ORIGINAL[opt]: r.append("original")
        if lr == pick[opt]["A"]: r.append("A")
        if lr == pick[opt]["B"]: r.append("B")
        return ", ".join(r) or "extra"
    cell = lambda s: (f"{fmt(s['median'])} [{fmt(s['low'])}-{fmt(s['high'])}]" if s["median"] is not None
                      else (f"{s['reached']}/{s['of']} reached" if s["reached"] else "not reached"))
    for opt in OPTS:
        for lr in rates[opt]:
            seeds = [measure(*cpu[run_id(opt, lr, 64, 40, sd)][:3]) for sd in (10, 11, 12) if run_id(opt, lr, 64, 40, sd) in cpu]
            if not seeds:
                continue
            measured[(opt, lr)] = seeds
            lev = summary([x.get("level") for x in seeds], need=1)
            rel = summary([x.get("relative") for x in seeds])
            ab = {t: summary([x.get("absolute", {}).get(t) for x in seeds]) for t in ("0.2", "0.3", "0.4")}
            lines.append(f"| {NAME[opt]} | {lr:g} | {roles(opt, lr)} | {fmt(lev['median'], 3)} [{fmt(lev['low'], 3)}-"
                         f"{fmt(lev['high'], 3)}] ({len(seeds)} seeds) | {cell(rel)} | " + " | ".join(cell(ab[t]) for t in ab) + " |")
    def val(x, target):
        return x.get("relative") if target == "relative" else x.get("absolute", {}).get(target)
    def compare(a_lr, m_lr, label):
        a, m = measured.get(("adam", a_lr)), measured.get(("muon", m_lr))
        if not a or not m:
            return None
        out = dict(label=label, adam_lr=a_lr, muon_lr=m_lr)
        row = f"| {label} | Adam {a_lr:g} / Muon {m_lr:g} |"
        for target in ("relative", "0.2", "0.3", "0.4"):
            am = summary([val(x, target) for x in a])["median"]; mm = summary([val(x, target) for x in m])["median"]
            wins = dict(muon_first=0, adam_first=0, tie=0, other=0)
            for xa, xm in zip(sorted(a, key=lambda x: x["seed"]), sorted(m, key=lambda x: x["seed"])):
                va, vm = val(xa, target), val(xm, target)
                k = "other" if va is None or vm is None else ("muon_first" if vm < va else ("adam_first" if va < vm else "tie"))
                wins[k] += 1
            out[target] = dict(adam=am, muon=mm, ratio=(am / mm if am and mm else None), **wins)
            row += f" {fmt(am)} / {fmt(mm)} ({fmt(am / mm, 2) if am and mm else '-'}x; Muon first {wins['muon_first']}/3) |"
        out["levels"] = (summary([x.get('level') for x in a], 1)["median"], summary([x.get('level') for x in m], 1)["median"])
        row += f" {out['levels'][0]:.3f} / {out['levels'][1]:.3f} |"
        lines.append(row)
        return out
    lines += ["", "## Adam vs Muon at d = 64 (Adam onset / Muon onset (Adam/Muon); seeds where Muon is first)", "",
              "| comparison | rates | relative onset | LF 0.2 | LF 0.3 | LF 0.4 | level Adam / Muon |", "|---|---|---|---|---|---|---|"]
    comps = [compare(3e-4, 0.03, "original settings (tuned at d = 20)"),
             compare(pick["adam"]["A"], pick["muon"]["A"], "criterion A (early learning)"),
             compare(pick["adam"]["B"], pick["muon"]["B"], "criterion B (final level)"),
             compare(pick["adam"]["A"], 0.01, "Adam A vs Muon 0.01 (deviation)")]
    best = {}
    for target in ("relative", "0.2", "0.3", "0.4"):
        for opt in ("adam", "muon"):
            cands = [(summary([val(x, target) for x in seeds])["median"], lr) for (o, lr), seeds in measured.items() if o == opt]
            cands = [c for c in cands if c[0] is not None]
            best[(opt, target)] = min(cands) if cands else None
    lines += ["", "## Best rate per target (lowest three-seed median onset among the rates run on CPU)", "",
              "| target | Adam: rate, onset | Muon: rate, onset | Adam / Muon |", "|---|---|---|---|"]
    for target in ("relative", "0.2", "0.3", "0.4"):
        a, m = best[("adam", target)], best[("muon", target)]
        lines.append(f"| {target} | {a[1]:g}, {fmt(a[0])} | {m[1]:g}, {fmt(m[0])} | {a[0] / m[0]:.2f} |" if a and m else f"| {target} | - | - | - |")
    # cross-device check: GPU confirmation runs that also ran on CPU
    lines += ["", "## Same job on GPU and CPU (cross-device check; prompts differ, initial weights equal)", "",
              "| run | GPU level / relative onset | CPU level / relative onset |", "|---|---|---|"]
    for key, (f, r, pth) in sorted(gpu.items()):
        if f["d"] == 64 and f["seed"] in (10, 11, 12) and key in cpu and r.get("status") == "completed":
            g, c = measure(f, r, pth), measure(*cpu[key][:3])
            lines.append(f"| {key} | {fmt(g.get('level'), 3)} / {fmt(g.get('relative'))} | {fmt(c.get('level'), 3)} / {fmt(c.get('relative'))} |")
    write("e3_confirm.json", dict(measured={f"{o}-{lr:g}": v for (o, lr), v in measured.items()}, comparisons=comps,
                                  best={f"{o}-{t}": v for (o, t), v in best.items()}))
    (OUT / "e3_confirm.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command = sys.argv[1]
    {"e3select": e3select, "sweeps": sweeps, "hybrid": hybrid, "fig5": fig5, "cost": cost, "e3table": e3table}[command]()
