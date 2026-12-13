"""Write the finished batch grid's tuning and confirmation outcomes, with scores, for the bracketing study.

  PYTHONPATH=src python -m icl.softmax_conditioning.bracket_prior <output prior.json>

Reads the merged results folder of icl.softmax_conditioning.batchgrid (its plan's root) and scores every
tuning run with batchgrid's own functions, so the bracketing study compares new runs with exactly the
numbers the grid selected on. Each tuning run also gets "score_whole", the same average over the whole run
(the bracketing plan's whole_run_score columns rank by it). Refuses unless every grid job has an outcome, every
outcome describes the job batchgrid lists under that name, and all runs carry one source hash, one torch version
and one CPU prompt hash. The record keeps both score windows, which the bracketing supervisor checks against its
own plan.
"""
import json
import sys
from pathlib import Path

from icl.softmax_conditioning import batchgrid as G

G.BLOCKS = None                       # every block of the merged results
WHOLE = G.PLAN["training"]["examples"]   # prompts in a whole run: the whole-run score's window


def main(output):
    runs, sources, versions, problems = {}, set(), set(), []
    for path in sorted((G.ROOT / "outcomes").glob("*.json")):
        o = json.loads(path.read_text())
        j = o.get("job")
        if j is None and path.stem.startswith("d"):
            continue                  # a dimension/context sweep run (e.g. an infrastructure failure): not used here
        if j is None:
            problems.append(f"{path.name}: no job recorded")
            continue
        if j["stage"] == "scaling":
            continue
        listed = G.job(j["kappa"], j["optimizer"], G.setting_of(j), j["seed"], j["stage"])
        if {k: v for k, v in j.items() if k != "source"} != listed:
            problems.append(f"{j['id']}: recorded job differs from batchgrid's")
        sources.add(o.get("source"))
        if o.get("status") == "completed":
            versions.add(o.get("torch"))
        entry = dict(stage=j["stage"], status=o["status"], steps=o.get("steps"), seconds=o.get("seconds"),
                     host=o.get("host"))
        if j["stage"] == "tune" and G.usable(o, j):
            entry["score"] = G.finished_score(j["id"])
            entry["score_whole"] = G.score(G.metrics(j["id"]), WHOLE)    # over the whole run (plan whole_run_score)
            if entry["score"] is None or entry["score_whole"] is None:
                problems.append(f"{j['id']}: completed but has no score")
        runs[j["id"]] = entry
    expected = [j["id"] for k in G.PLAN["conditions"] for opt in G.OPTIMIZERS for j in G.tuning(k, opt)]
    absent = [key for key in expected if key not in runs]
    if absent:
        problems.append(f"{len(absent)} grid jobs have no outcome (e.g. {absent[0]})")
    if len(sources) != 1:
        problems.append(f"outcomes carry {len(sources)} source hashes: {sorted(map(str, sources))}")
    if len(versions) != 1 or None in versions:
        problems.append(f"completed runs carry torch versions {sorted(map(str, versions))}")
    prompts = {json.loads(p.read_text())["prompt_sha256"] for p in G.ROOT.glob("device-cpu*.json")}
    if len(prompts) != 1:
        problems.append(f"{len(prompts)} CPU prompt hashes among the grid's hosts")
    if problems:
        raise SystemExit("refusing to write the prior:\n  " + "\n  ".join(problems))
    record = dict(schema=1, base_root=str(G.ROOT), base_plan=str(G.PLAN_PATH), source=sources.pop(),
                  torch=versions.pop(), device_prompt_sha256=prompts.pop(), score_examples=G.PLAN["score_examples"],
                  whole_examples=WHOLE, runs=runs)
    Path(output).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tune = sum(e["stage"] == "tune" for e in runs.values())
    print(f"wrote {output}: {tune} tuning and {len(runs) - tune} confirmation runs, source {record['source'][:12]}, "
          f"torch {record['torch']}, scores over the first {record['score_examples']} prompts")


if __name__ == "__main__":
    main(sys.argv[1])
