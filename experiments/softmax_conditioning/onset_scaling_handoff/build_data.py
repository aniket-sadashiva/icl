"""Export every SGD batch-sweep run and the existing Adam/Muon onset data.

This reads completed training outputs only. It never launches or resumes a run.
Run with ``--icl-root`` pointing to Nandan's ICL workspace and its artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIELDS = (
    "optimizer", "batch_size", "d", "N", "seed", "run_id", "source",
    "eval_spacing_updates", "late_learned_fraction", "relative_onset_updates",
    "onset_10_updates", "onset_50_updates", "final_mse_normalized",
)


def sgd_measurements(icl_root: Path, archive: ZipFile) -> list[dict]:
    """Read all 156 SGD runs; each metric is an evaluation of a whole prompt."""
    report = json.loads((icl_root / "reports/softmax-batch-sweep/summary.json").read_text())
    runs = report["runs"]
    if len(runs) != 156:
        raise ValueError(f"Expected 156 SGD runs, found {len(runs)}")
    rows: list[dict] = []
    for run in sorted(runs, key=lambda r: (r["d"], r["N"], r["batch_size"], r["seed"])):
        if run["status"] != "completed" or run["batch_size"] not in (128, 256, 512, 1024):
            raise ValueError(f"Unexpected SGD run: {run['run_id']}")
        source = icl_root / "artifacts/runs" / run["run_id"] / "metrics.jsonl"
        history_bytes = source.read_bytes()
        archive.writestr(f"sgd_histories/{run['run_id']}.jsonl", history_bytes)
        history = [json.loads(line) for line in history_bytes.splitlines()]
        last_step = max(point["step"] for point in history)
        grid = [point for point in history if point["step"] % 100 == 0]
        if last_step != 12000 or [point["step"] for point in grid] != list(range(0, 12001, 100)):
            raise ValueError(f"Unexpected evaluation schedule: {run['run_id']}")
        late_level = median(point["learned_fraction"] for point in grid
                            if point["step"] >= last_step - 1000)
        onset = None
        if late_level >= 0.05:
            onset = next((grid[i]["step"] for i in range(len(grid) - 1)
                          if grid[i]["learned_fraction"] >= late_level / 2
                          and grid[i + 1]["learned_fraction"] >= late_level / 2), None)
        rows.append({
            "optimizer": "sgd", "batch_size": run["batch_size"],
            "d": run["d"], "N": run["N"], "seed": run["seed"],
            "run_id": run["run_id"], "source": "nandan_batch_sweep",
            "eval_spacing_updates": 100, "late_learned_fraction": late_level,
            "relative_onset_updates": onset, "onset_10_updates": run["onset_10"],
            "onset_50_updates": run["onset_50"],
            "final_mse_normalized": run["final_mse"],
        })
    return rows


def adaptive_measurements() -> list[dict]:
    """Extract Aniket's existing per-seed relative onset and late level."""
    data = REPO / "experiments/softmax_conditioning/data"
    relative = json.loads((data / "scaling_followup.json").read_text())["relative"]
    summary = json.loads((data / "scaling_summary.json").read_text())
    rows: list[dict] = []
    for key, cell in sorted(relative.items()):
        d, n = cell["d"], cell["N"]
        if key != f"d{d}-N{n}":
            raise ValueError(f"Unexpected cell key: {key}")
        for optimizer in ("adam", "muon"):
            onsets = cell[f"relative_onset_{optimizer}"]
            levels = cell[f"level_{optimizer}"]
            finals = summary[key][f"final_{optimizer}"]
            if len(onsets) != len(levels) or len(onsets) != len(finals) or len(onsets) != 3:
                raise ValueError(f"Expected three seeds: {key}/{optimizer}")
            for seed, onset, level, final in zip((10, 11, 12), onsets, levels, finals):
                rows.append({
                    "optimizer": optimizer, "batch_size": 128,
                    "d": d, "N": n, "seed": seed,
                    "run_id": "", "source": "aniket_scaling_followup",
                    "eval_spacing_updates": 10,
                    "late_learned_fraction": level,
                    "relative_onset_updates": onset,
                    "onset_10_updates": "",
                    "onset_50_updates": summary[key][f"onset_{optimizer}"][seed - 10],
                    "final_mse_normalized": final,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icl-root", required=True, type=Path,
                        help="Nandan ICL checkout with reports and artifacts")
    args = parser.parse_args()
    with ZipFile(HERE / "sgd_histories.zip", "w", compression=ZIP_DEFLATED,
                 compresslevel=9) as archive:
        rows = sgd_measurements(args.icl_root.resolve(), archive)
    rows += adaptive_measurements()
    if len(rows) != 234:
        raise ValueError(f"Expected 234 per-seed records, found {len(rows)}")
    with (HERE / "onset_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} per-seed rows and 156 SGD histories to {HERE}")


if __name__ == "__main__":
    main()
