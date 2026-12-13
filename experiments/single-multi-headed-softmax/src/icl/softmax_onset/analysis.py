"""Read-only onset summaries and PNG plots from recorded softmax runs."""
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np
from icl.registry import artifact_root, atomic_json

REPO = Path(__file__).resolve().parents[3]


def sustained_onset(rows: list[dict], threshold: float) -> int | None:
    """First update beginning two consecutive evaluations above threshold."""
    for left, right in zip(rows, rows[1:]):
        if left["learned_fraction"] >= threshold and right["learned_fraction"] >= threshold:
            return left["step"]
    return None


def median_onset(group: list[dict], expected_seeds: int) -> tuple[str, int | None]:
    """Identify the median only when enough completed seeds have crossed.

    With three seeds, two observed crossings identify the median even if the
    third run remains censored. No observations are inferred for unrun cells.
    """
    if len(group) != expected_seeds or not all(row["completed"] for row in group):
        return "unmeasured", None
    observed = sorted(row["onset_50"] for row in group if row["onset_50"] is not None)
    if len(observed) < (expected_seeds // 2 + 1):
        return "censored", None
    return "observed", observed[expected_seeds // 2]


def plot_onset_heatmap(rows: list[dict], plan: dict, destination: Path) -> None:
    """Plot only measured d/N cells; never interpolate a missing grid cell."""
    ds = plan["dimension_sweep"]
    ns = plan["context_sweep"]
    optimizers = list(plan["learning_rates"])
    main = [row for row in rows if row["phase"] == "axes"]
    cmap = plt.get_cmap("viridis")
    norm = mcolors.LogNorm(vmin=100, vmax=plan["steps"])
    unmeasured = mcolors.to_rgba("#eff1f4")
    censored = mcolors.to_rgba("#8b919b")
    fig, panels = plt.subplots(1, len(optimizers), figsize=(15.5, 7.6),
                              sharey=True, layout="constrained")
    for panel, optimizer in zip(panels, optimizers):
        image = [[unmeasured for _ in ds] for _ in ns]
        annotations = []
        for yi, n in enumerate(ns):
            for xi, d in enumerate(ds):
                group = [row for row in main if row["optimizer"] == optimizer
                         and row["d"] == d and row["N"] == n]
                status, onset = median_onset(group, len(plan["main_seeds"]))
                if status == "observed":
                    image[yi][xi] = cmap(norm(onset))
                    label = f"{onset / 1000:g}k" if onset >= 1000 else str(onset)
                    ink = "white" if norm(onset) < .55 else "black"
                    annotations.append((xi, yi, label, ink))
                elif status == "censored":
                    image[yi][xi] = censored
                    annotations.append((xi, yi, ">12k", "white"))
        panel.imshow(image, origin="lower", interpolation="none", aspect="equal")
        for x, y, label, ink in annotations:
            panel.text(x, y, label, ha="center", va="center", fontsize=8.5,
                       color=ink, fontweight="medium")
        panel.set_xticks(range(len(ds)), [str(d) for d in ds])
        panel.set_yticks(range(len(ns)), [str(n) for n in ns])
        panel.tick_params(axis="both", length=0, labelleft=True)
        panel.set_xticks([x - .5 for x in range(1, len(ds))], minor=True)
        panel.set_yticks([y - .5 for y in range(1, len(ns))], minor=True)
        panel.grid(which="minor", color="white", linewidth=1.2)
        panel.tick_params(which="minor", length=0)
        panel.set_title(f"{optimizer.upper()}  ·  LR {next(row['lr'] for row in main if row['optimizer'] == optimizer):g}")
        panel.set_xlabel("Input dimension d")
    panels[0].set_ylabel("Training context N")
    fig.suptitle("ICL onset: median update reaching half the available signal\n"
                 "Gray: no median onset by 12k   ·   Light gray: not trained", fontsize=12)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=panels,
                            shrink=.75, pad=.015)
    colorbar.set_label("Training updates to onset")
    colorbar.set_ticks([100, 200, 500, 1000, 2000, 5000, 12000])
    colorbar.set_ticklabels(["100", "200", "500", "1k", "2k", "5k", "12k"])
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_loss_curves(manifest: dict, curves: dict[str, list[dict]], destination: Path,
                     axis: str) -> None:
    """Show every trained seed and its median test MSE for one sweep axis."""
    plan = manifest["plan"]
    if axis == "d":
        cells = [(d, plan["dimension_sweep_N"]) for d in plan["dimension_sweep"]]
        columns = 3
        fixed_text = f"N={plan['dimension_sweep_N']}"
    elif axis == "N":
        cells = [(plan["context_sweep_d"], n) for n in plan["context_sweep"]]
        columns = 4
        fixed_text = f"d={plan['context_sweep_d']}"
    else:
        raise ValueError("axis must be d or N")
    colors = {"sgd": "#0072B2", "adam": "#D55E00", "muon": "#009E73"}
    rows = (len(cells) + columns - 1) // columns
    fig, panels = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.1 * rows),
                              sharex=True, layout="constrained")
    for panel, (d, n) in zip(panels.flat, cells):
        maximum = 1.05
        for optimizer, color in colors.items():
            group = [entry for entry in manifest["runs"]
                     if entry["phase"] == "axes" and entry["config"]["d"] == d
                     and entry["config"]["N"] == n
                     and entry["config"]["optimizer"]["name"] == optimizer]
            if len(group) != len(plan["main_seeds"]):
                raise ValueError(f"Missing {optimizer} seed at d={d}, N={n}")
            traces = []
            for entry in group:
                points = curves[entry["run_id"]]
                steps = np.array([point["step"] for point in points])
                loss = np.array([point["normalized_mse"] for point in points])
                if traces and not np.array_equal(steps, reference_steps):
                    raise ValueError("Unequal evaluation grids across seeds")
                reference_steps = steps
                traces.append(loss)
                panel.plot(steps, loss, color=color, lw=.75, alpha=.25)
                maximum = max(maximum, float(loss.max()))
            panel.plot(reference_steps, np.median(traces, axis=0),
                       color=color, lw=2.1, label=optimizer.upper())
        bayes_floor = max(0., 1. - n / d)
        panel.axhline(bayes_floor, color="#424851", ls="--", lw=1.3)
        panel.set_title(f"d={d}, N={n}", fontsize=10)
        panel.set_xscale("symlog", linthresh=100)
        panel.set_xlim(0, plan["steps"])
        panel.set_xticks([0, 100, 1000, 10000], labels=["0", "100", "1k", "10k"])
        panel.set_ylim(0, maximum * 1.04)
        panel.grid(alpha=.18)
    for panel in list(panels.flat)[len(cells):]:
        panel.set_visible(False)
    handles = [Line2D([0], [0], color=color, lw=2.1, label=name.upper())
               for name, color in colors.items()]
    handles.append(Line2D([0], [0], color="#424851", ls="--", lw=1.3,
                          label="Bayes floor"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=4, frameon=False)
    fig.suptitle(f"Validation loss as {axis} varies ({fixed_text})\n"
                 "Thin lines: individual seeds   ·   Thick lines: median", fontsize=12)
    fig.supxlabel("Training updates m (linear to 100, log thereafter)")
    fig.supylabel("Fresh-task MSE / d")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_final_mse_by_dimension(rows: list[dict], plan: dict,
                                destination: Path) -> None:
    """Compare final raw and dimension-normalized query MSE at fixed N."""
    ds = plan["dimension_sweep"]
    n = plan["dimension_sweep_N"]
    main = [row for row in rows if row["phase"] == "axes" and row["N"] == n]
    colors = {"sgd": "#0072B2", "adam": "#D55E00", "muon": "#009E73"}
    fig, panels = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for optimizer, color in colors.items():
        medians = [[], []]
        for d in ds:
            group = [row for row in main if row["optimizer"] == optimizer and row["d"] == d]
            if len(group) != len(plan["main_seeds"]) or not all(row["completed"] for row in group):
                raise ValueError(f"Incomplete final MSE at d={d}, N={n}, optimizer={optimizer}")
            raw = np.array([row["final_mse"] * d for row in group])
            normalized = raw / d
            for panel, values in zip(panels, (raw, normalized)):
                for index, value in enumerate(values):
                    panel.scatter(d * (1 + (index - 1) * .025), value,
                                  color=color, alpha=.45, s=24, zorder=3)
            medians[0].append(float(np.median(raw)))
            medians[1].append(float(np.median(normalized)))
        for panel, values in zip(panels, medians):
            panel.plot(ds, values, "o-", color=color, lw=2, ms=4, label=optimizer.upper())
    panels[0].plot(ds, [max(d - n, 0) for d in ds], "--", color="#333941",
                   lw=1.3, label="Bayes floor")
    panels[1].plot(ds, [max(1 - n / d, 0) for d in ds], "--",
                   color="#333941", lw=1.3)
    panels[0].plot(ds, ds, ":", color="#888e99", lw=1.3,
                   label="Zero predictor")
    panels[1].axhline(1, ls=":", color="#888e99", lw=1.3)
    for panel in panels:
        panel.set(xscale="log", xlabel="Input dimension d")
        panel.set_xticks(ds, [str(d) for d in ds])
        panel.set_xlim(ds[0] * .85, ds[-1] * 1.15)
        panel.set_ylim(bottom=0)
        panel.grid(alpha=.2)
    panels[0].set_ylabel("Final fresh-task MSE")
    panels[1].set_ylabel("Final fresh-task MSE / d")
    panels[1].set_ylim(0, 1.1)
    panels[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Final error after {plan['steps']:,} updates · N={n}\n"
                 "Lines: median of three seeds   ·   Dots: individual seeds", fontsize=11)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def summarize(root: Path | None = None) -> Path:
    root = artifact_root() if root is None else root
    folder = root / "softmax-onset"
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = []
    curves = {}
    for entry in manifest["runs"]:
        run = root / "runs" / entry["run_id"]
        path = run / "metrics.jsonl"
        if not path.exists():
            continue
        with path.open() as handle:
            curve = [json.loads(line) for line in handle]
        c = entry["config"]
        horizon = manifest["plan"]["pilot_steps"] if entry["phase"] == "pilot" else c["steps"]
        curve = [point for point in curve if point["step"] <= horizon]
        complete = curve[-1]["step"] == horizon and not (run / "diverged.json").exists()
        if entry["phase"] == "axes" and complete:
            curves[entry["run_id"]] = curve
        rows.append(dict(run_id=entry["run_id"], phase=entry["phase"],
                         optimizer=c["optimizer"]["name"], lr=c["optimizer"]["lr"],
                         seed=c["model_seed"] - 300000, d=c["d"], N=c["N"],
                         completed=complete, last_step=curve[-1]["step"],
                         onset_10=sustained_onset(curve, .1),
                         onset_50=sustained_onset(curve, .5),
                         final_fraction=curve[-1]["learned_fraction"],
                         final_mse=curve[-1]["normalized_mse"],
                         final_label_effect=curve[-1]["label_effect"]))
    atomic_json(folder / "onset-summary.json", rows)
    for axis, fixed, values in (("d", "N", manifest["plan"]["dimension_sweep"]),
                                ("N", "d", manifest["plan"]["context_sweep"])):
        fixed_value = (manifest["plan"]["dimension_sweep_N"] if fixed == "N"
                       else manifest["plan"]["context_sweep_d"])
        fig, panel = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
        colors = {"sgd": "#0072B2", "adam": "#D55E00", "muon": "#009E73"}
        offsets = {"sgd": .97, "adam": 1.0, "muon": 1.03}
        any_censored = False
        for optimizer in manifest["plan"]["learning_rates"]:
            eligible = [r for r in rows if r["phase"] == "axes" and r["optimizer"] == optimizer
                        and r[fixed] == fixed_value]
            xs, medians = [], []
            for value in values:
                group = [r for r in eligible if r[axis] == value and r["completed"]]
                observed = [r["onset_50"] for r in group if r["onset_50"] is not None]
                if len(group) != len(manifest["plan"]["main_seeds"]):
                    continue
                xs.append(value)
                # For three seeds, a median is identified only after at least
                # two have crossed. Censoring the third cannot move it earlier.
                if len(observed) >= 2:
                    medians.append(sorted(observed)[1])
                else:
                    medians.append(float("nan"))
                censored = [r for r in group if r["onset_50"] is None]
                if censored:
                    any_censored = True
                    panel.scatter(value * offsets[optimizer], group[0]["last_step"],
                                  marker="v", color=colors[optimizer], s=24 + 12 * len(censored),
                                  alpha=.75)
            if xs:
                panel.plot(xs, medians, "o-", color=colors[optimizer], label=optimizer)
        panel.set(xlabel=f"{axis} ({fixed}={fixed_value})",
                  ylabel="Half-signal onset (updates)", xscale="log", yscale="log")
        panel.grid(alpha=.2)
        if panel.lines:
            panel.legend()
        if any_censored:
            panel.text(.02, .02, "Triangles: no onset by 12k updates",
                       transform=panel.transAxes, fontsize=8, color="0.35")
        fig.savefig(folder / f"onset-vs-{axis}.png", dpi=160)
        plt.close(fig)
    plot_onset_heatmap(rows, manifest["plan"], folder / "onset-heatmap.png")
    for axis in ("d", "N"):
        plot_loss_curves(manifest, curves, folder / f"loss-curves-vs-{axis}.png", axis)
    plot_final_mse_by_dimension(rows, manifest["plan"], folder / "final-mse-vs-d.png")
    report = REPO / "reports/softmax-onset"
    report.mkdir(parents=True, exist_ok=True)
    for name in ("onset-summary.json", "onset-vs-d.png", "onset-vs-N.png",
                 "onset-heatmap.png", "loss-curves-vs-d.png", "loss-curves-vs-N.png",
                 "final-mse-vs-d.png"):
        shutil.copy2(folder / name, report / name)
    return folder


if __name__ == "__main__":
    print(summarize())
