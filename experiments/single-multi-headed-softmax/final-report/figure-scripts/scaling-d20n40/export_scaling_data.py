"""Onsets of the dimension and context-length sweeps at one batch size (run anywhere with the results).

  python export_scaling_data.py <sweep results folder (outcomes/, runs/)> out.json [batch size]
                                [--anchor d,N] [--min-seeds k]

The sweep runs are batch64_scaling.py's (batch 64, for the poster) or batch_scaling.py's (batch 256 and 512):
kappa = 1, the 13 (d, N) points of the batch grid's sweeps, seeds 10-12, every optimizer at the batch size with its
bracketed setting for that batch size. With a batch size, only that batch size's runs are read (a folder may hold
several); without one, the folder must hold a single batch size. --anchor gives the sweeps' fixed values (default
8,31: the d sweep runs at N = 31, the N sweep at d = 8; the GPU sweep of 2026-12-07 uses 20,40). --min-seeds (default
2) is how many seeds a point needs; with one seed (--min-seeds 1) a point is drawn when that seed learned. Onset is the relative onset the report and the
batch grid's sweep figure use: level = median learned fraction over the last 128,000 prompts; onset = prompts seen
at the first of two evaluations in a row at or above half the level; level < 0.05 = did not learn. A point gets a
median when at least two of its three seeds learned. A run that diverged (its training loss blew up) is a real outcome
of its setting: it counts as a seed that never reached onset (it has no late level) and is counted in "diverged".
"""
import json
import re
import statistics
import sys
from pathlib import Path

args = sys.argv[1:]
def option(name, default):
    if name in args:
        i = args.index(name)
        value = args[i + 1]
        del args[i:i + 2]
        return value
    return default
ANCHOR = option("--anchor", "8,31")
MIN_SEEDS = int(option("--min-seeds", "2"))
ROOT, OUT = Path(args[0]), Path(args[1])
BATCH = int(args[2]) if len(args) > 2 else None
LEVEL_WINDOW = 128_000
N_AXIS_D, D_AXIS_N = (int(v) for v in ANCHOR.split(","))      # the N sweep's d, the d sweep's N


def relative(rows):
    rows = [r for r in rows if "learned_fraction" in r]
    end = rows[-1]["examples"]
    level = statistics.median(r["learned_fraction"] for r in rows if r["examples"] >= end - LEVEL_WINDOW)
    if level < 0.05:
        return None, level
    half = level / 2
    return next((a["examples"] for a, b in zip(rows, rows[1:])
                 if a["learned_fraction"] >= half and b["learned_fraction"] >= half), None), level


runs, problems = [], []
for path in sorted((ROOT / "outcomes").glob("d*-N*.json")):
    record = json.loads(path.read_text())
    m = re.match(r"d(\d+)-N(\d+)-([a-z]+)-.*-B(\d+)-s(\d+)(-steps\d+)?$", path.stem)   # optional run-length suffix
    if BATCH is not None and int(m[4]) != BATCH:
        continue
    if record.get("status") == "diverged":
        runs.append(dict(d=int(m[1]), N=int(m[2]), optimizer=m[3], batch_size=int(m[4]), seed=int(m[5]),
                         onset=None, level=None, diverged=True))
        continue
    if record.get("status") != "completed":
        problems.append(f"{path.stem}: {record.get('status')}")
        continue
    rows = [json.loads(line) for line in (ROOT / "runs" / path.stem / "metrics.jsonl").open()]
    on, level = relative(rows)
    runs.append(dict(d=int(m[1]), N=int(m[2]), optimizer=m[3], batch_size=int(m[4]), seed=int(m[5]),
                     onset=on, level=level))
batches = {r["batch_size"] for r in runs}
assert len(batches) == 1, f"several batch sizes {sorted(batches)}: pass one"
BATCH = batches.pop()
points = []
for axis, pick in (("d", lambda r: r["N"] == D_AXIS_N), ("N", lambda r: r["d"] == N_AXIS_D)):
    for opt in ("muon", "adam", "sgd"):
        for value in sorted({r[axis] for r in runs if pick(r)}):
            seeds = [r for r in runs if pick(r) and r["optimizer"] == opt and r[axis] == value]
            reached = [r["onset"] for r in seeds if r["onset"] is not None]
            ok = len(seeds) >= MIN_SEEDS and len(reached) * 3 >= 2 * len(seeds)
            levels = [r["level"] for r in seeds if r["level"] is not None]
            point = dict(axis=axis, optimizer=opt, d=seeds[0]["d"] if seeds else None,
                         N=seeds[0]["N"] if seeds else None, seeds=len(seeds), learned=len(reached),
                         median=statistics.median(reached) if ok else None,
                         low=min(reached) if ok else None, high=max(reached) if ok else None,
                         level=statistics.median(levels) if levels else None)
            if any(r.get("diverged") for r in seeds):
                point["diverged"] = sum(1 for r in seeds if r.get("diverged"))
            points.append(point)
OUT.write_text(json.dumps(dict(batch_size=BATCH, anchor=dict(d=N_AXIS_D, N=D_AXIS_N), ylabel="prompts to ICL onset", runs=runs, points=points,
                               problems=problems), indent=1))
print(f"{len(runs)} completed runs, {len(problems)} not completed; points without a median: "
      f"{[(p['axis'], p['optimizer'], p[p['axis']]) for p in points if p['median'] is None]}")
