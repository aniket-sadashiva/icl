"""Per-update speed of the running trials, from their metrics (step, seconds), grouped by optimizer and batch size."""
import json, glob, os, statistics, collections
root = os.environ["R"]
by = collections.defaultdict(list)
for f in glob.glob(f"{root}/runs/*/metrics.jsonl"):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    rows = [r for r in rows if "seconds" in r]
    if len(rows) < 3 or rows[-1]["step"] == 0:
        continue
    key = os.path.basename(os.path.dirname(f))
    opt = key.split("-")[1]
    batch = int(key.split("-B")[1].split("-")[0])
    a, b = rows[1], rows[-1]
    by[(opt, batch)].append((b["seconds"] - a["seconds"]) / (b["step"] - a["step"]))
for (opt, batch), v in sorted(by.items()):
    steps = 1536000 // batch
    print(f"{opt:5s} B={batch:<4d} n={len(v):2d}  {statistics.median(v) * 1000:7.1f} ms/update (incl. evals)  -> full run ~{statistics.median(v) * steps / 60:5.0f} min")
