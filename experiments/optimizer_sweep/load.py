"""Load finished sweep chunks into one set of arrays, and compare two sweeps.

    from load import load_sweep
    sweep = load_sweep("path/to/<sweep_id>")
    sweep["runs"]                     # dict of [runs] columns: optimizer, lr, ..., epsilon, seed
    sweep["steps"]                    # [evals]
    sweep["metrics"]["test_risk"]     # [evals, runs]
    load_sweep(path, params=True)["params"]  # [evals, runs, 3, D, D] Q/K/V (~4 GB for the full sweep)

    python load.py compare SWEEP_A SWEEP_B   # max differences between matching chunks
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


def _chunk_files(folder: Path) -> list[Path]:
    folder = Path(folder)
    files = sorted((folder / "chunks").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No finished chunks under {folder / 'chunks'}")
    return files


def load_sweep(folder, params: bool = False) -> dict:
    """Concatenate every finished chunk along the run axis.

    Metrics after a run's divergence step are NaN; `runs['diverged_step']` is
    -1 for runs that never diverged. `meta` lists each chunk's metadata
    (device, git commit, timings, zero-predictor risks).
    """
    files = _chunk_files(folder)
    steps, metas, runs, metrics, trajectories = None, [], {}, {}, []
    for path in files:
        with np.load(path) as f:
            if steps is None:
                steps = np.array(f["steps"])
            elif not np.array_equal(steps, f["steps"]):
                raise ValueError(f"{path.name} uses a different evaluation schedule")
            metas.append(json.loads(str(f["meta"])))
            for key in f.files:
                if key.startswith("run_"):
                    runs.setdefault(key[4:], []).append(np.array(f[key]))
                elif key.startswith("metric_"):
                    metrics.setdefault(key[7:], []).append(np.array(f[key]))
            runs.setdefault("diverged_step", []).append(np.array(f["diverged_step"]))
            if params:
                trajectories.append(np.array(f["params"]))
    out = {"steps": steps, "meta": metas,
           "runs": {k: np.concatenate(v) for k, v in runs.items()},
           "metrics": {k: np.concatenate(v, axis=1) for k, v in metrics.items()}}
    if params:
        out["params"] = np.concatenate(trajectories, axis=1)
    return out


def runs_dataframe(sweep: dict):
    """The run table as a pandas DataFrame (pandas is optional)."""
    import pandas as pd
    return pd.DataFrame(sweep["runs"])


def compare(folder_a, folder_b) -> dict:
    """Largest absolute/relative metric differences between matching chunks."""
    a_files = {p.name: p for p in _chunk_files(folder_a)}
    b_files = {p.name: p for p in _chunk_files(folder_b)}
    report = {}
    for name in sorted(a_files.keys() & b_files.keys()):
        with np.load(a_files[name]) as a, np.load(b_files[name]) as b:
            worst_abs, worst_rel = 0.0, 0.0
            for key in a.files:
                if not key.startswith("metric_"):
                    continue
                x, y = a[key].astype(np.float64), b[key].astype(np.float64)
                if not np.array_equal(np.isnan(x), np.isnan(y)):
                    worst_abs = worst_rel = float("inf")
                    continue
                finite = ~np.isnan(x)
                diff = np.abs(x[finite] - y[finite])
                if diff.size:
                    worst_abs = max(worst_abs, float(diff.max()))
                    worst_rel = max(worst_rel, float((diff / np.maximum(np.abs(y[finite]), 1e-6)).max()))
            report[name] = {"max_abs": worst_abs, "max_rel": worst_rel,
                            "diverged_equal": bool(np.array_equal(a["diverged_step"], b["diverged_step"]))}
    return report


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        print(json.dumps(compare(sys.argv[2], sys.argv[3]), indent=2))
    else:
        print(__doc__)
