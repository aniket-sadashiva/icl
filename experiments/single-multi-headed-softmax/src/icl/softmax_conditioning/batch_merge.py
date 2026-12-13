"""Merge the hosts' local batch-grid or bracketing folders (extracted side by side) into one results folder.

  PYTHONPATH=src python -m icl.softmax_conditioning.batch_merge <destination> <host folder> [<host folder> ...]

Blocks are disjoint, so outcomes, runs and claims must never collide; a collision stops the merge.
Each host's source.json and device-cpu.json are kept as source-<host>.json and device-cpu-<host>.json, and the
merge checks that all hosts recorded the same code, plan and CPU prompts, and, where the hosts recorded them
(the bracketing study does), the same prior, torch version and CPU instruction set.
"""
import json, shutil, sys
from pathlib import Path

dest, sources = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
for sub in ("outcomes", "runs", "claims"):
    (dest / sub).mkdir(parents=True, exist_ok=True)
prints = {}
for src in sources:
    host = json.loads((src / "source.json").read_text())["host"]
    prints[host] = {k: json.loads((src / name).read_text())[k] for name, k in
                    (("source.json", "source"), ("source.json", "grid"), ("source.json", "plan"), ("device-cpu.json", "prompt_sha256"))}
    prints[host].update({k: json.loads((src / name).read_text()).get(k) for name, k in
                         (("source.json", "prior"), ("device-cpu.json", "torch"), ("device-cpu.json", "cpu_capability"))})
    for sub in ("outcomes", "claims"):
        for f in (src / sub).iterdir():
            target = dest / sub / f.name
            if target.exists():
                raise SystemExit(f"collision: {sub}/{f.name} from {host}")
            shutil.copy2(f, target)
    for d in (src / "runs").iterdir():
        target = dest / "runs" / d.name
        if target.exists():
            raise SystemExit(f"collision: runs/{d.name} from {host}")
        shutil.copytree(d, target)
    for name in ("source.json", "device-cpu.json"):
        shutil.copy2(src / name, dest / name.replace(".json", f"-{host}.json"))
    for log in src.glob("supervise-*.log"):
        shutil.copy2(log, dest / log.name)
values = list(prints.values())
if any(v != values[0] for v in values):
    raise SystemExit(f"hosts recorded different code, plan or CPU prompts: {prints}")
shutil.copy2(dest / f"source-{next(iter(prints))}.json", dest / "source.json")
print(f"merged {len(sources)} hosts into {dest}: {sum(1 for _ in (dest / 'outcomes').iterdir())} outcomes; "
      f"all hosts agree on code, plan and CPU prompts")
