"""A 32-core CPU allocation split into isolated four-core experiment workers.

The coordinator owns the central compute lease. Each worker gets a private slot
lock/registry while sharing run artifacts and per-run claims. This lets the frozen
training code run unchanged. The coordinator mirrors worker outcomes centrally.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import sys
import time

from icl.registry import atomic_json, lease, record

REPO = Path(__file__).resolve().parents[3]
WORKER = """import ctypes,json,os,signal,sys
expected=int(os.environ['ICL_COORDINATOR_PID'])
ctypes.CDLL(None).prctl(1,signal.SIGTERM)
if os.getppid()!=expected:sys.exit('Coordinator exited before worker startup')
from icl.training.run import run
run(json.load(open(sys.argv[1])),stop_after=int(sys.argv[2]))
"""


def cpu_layout(total=32, per_worker=4):
    available = sorted(os.sched_getaffinity(0))
    if total > 32 or total > len(available) or total % per_worker:
        raise ValueError(
            "CPU allocation must fit host affinity, be divisible and be <=32"
        )
    return [available[i : i + per_worker] for i in range(0, total, per_worker)]


def execute_many(root: Path, entries: list[dict], target: int, total=32):
    """Run missing work under one aggregate reservation; reuse completed prefixes."""
    from icl.training.run import identity

    pending = []
    for entry in entries:
        if identity(entry["config"])[0] != entry["run_id"]:
            raise RuntimeError("Training source drift")
        folder = root / "runs" / entry["run_id"]
        checkpoint = folder / "checkpoint-manifest.json"
        step = json.loads(checkpoint.read_text())["step"] if checkpoint.exists() else 0
        if (
            (folder / "summary.json").exists()
            or (folder / "diverged.json").exists()
            or step >= target
        ):
            continue
        pending.append((entry, target - step))
    if not pending:
        return
    layout = cpu_layout(total)
    pool = root / "tuning-persistence/cpu-pool"
    pool.mkdir(parents=True, exist_ok=True)
    with lease(root / "compute.lock"):
        # Precreate the shared source archive before children can race to publish it.
        _, spec = identity(pending[0][0]["config"])
        archive = (
            root
            / "source-snapshots"
            / hashlib.sha256(
                json.dumps(spec["source_hashes"], sort_keys=True).encode()
            ).hexdigest()
        )
        if not archive.exists():
            for name in spec["source_hashes"]:
                destination = archive / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / name, destination)
            atomic_json(archive / "manifest.json", spec["source_hashes"])
        slots = Queue()
        for i, cpus in enumerate(layout):
            slot = pool / f"slot-{i}"
            slot.mkdir(exist_ok=True)
            for name in ["runs", "source-snapshots"]:
                link = slot / name
                if not link.exists():
                    link.symlink_to(root / name, target_is_directory=True)
            slots.put((slot, cpus))
        atomic_json(
            pool / "allocation.json",
            dict(
                total_cores=total,
                worker_cores=4,
                cpu_sets=layout,
                coordinator_pid=os.getpid(),
                started=time.time(),
                worker_code=WORKER,
            ),
        )

        def launch(job):
            entry, additional = job
            slot, cpus = slots.get()
            try:
                folder = root / "runs" / entry["run_id"]
                folder.mkdir(parents=True, exist_ok=True)
                recipe = pool / (entry["run_id"] + ".json")
                atomic_json(recipe, entry["config"])
                log = folder / f"pool-{time.time_ns()}.log"
                env = os.environ | {
                    "ICL_ARTIFACT_ROOT": str(slot),
                    "ICL_COORDINATOR_PID": str(os.getpid()),
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "4",
                    "MKL_NUM_THREADS": "4",
                    "OPENBLAS_NUM_THREADS": "4",
                    "NUMEXPR_NUM_THREADS": "4",
                    "MPLBACKEND": "Agg",
                }
                with log.open("w") as output:
                    process = subprocess.Popen(
                        [
                            "taskset",
                            "-c",
                            ",".join(map(str, cpus)),
                            sys.executable,
                            "-c",
                            WORKER,
                            str(recipe),
                            str(additional),
                        ],
                        cwd=REPO,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                    record(
                        root,
                        entry["run_id"],
                        "running",
                        dict(
                            pid=process.pid,
                            cpu_set=cpus,
                            log=str(log),
                            coordinator=os.getpid(),
                        ),
                    )
                    code = process.wait()
                status = (
                    "completed"
                    if (folder / "summary.json").exists()
                    else "diverged"
                    if (folder / "diverged.json").exists()
                    else "interrupted"
                    if code == 0
                    else "failed"
                )
                record(
                    root,
                    entry["run_id"],
                    status,
                    dict(
                        path=str(folder), cpu_set=cpus, log=str(log), return_code=code
                    ),
                )
                if code:
                    raise RuntimeError(f"Worker failed: {entry['run_id']}; see {log}")
            finally:
                slots.put((slot, cpus))

        with ThreadPoolExecutor(max_workers=len(layout)) as workers:
            list(workers.map(launch, pending))
        atomic_json(
            pool / "last-batch.json",
            dict(finished=time.time(), jobs=len(pending), total_cores=total),
        )


from contextlib import contextmanager


@contextmanager
def gpu_reservation(root: Path, folder: Path, cores: int = 4):
    """One shared GPU job; yields a process-local allocation for serial recipes.

    The caller retains this context across its queue. Nested trainers verify the
    owner PID and affinity rather than attempting to acquire the same lock twice.
    No external GPU process is terminated or displaced.
    """
    if not 1 <= cores <= 32:
        raise ValueError('Require 1..32 CPU cores')
    with lease(root/'compute.lock'):
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                      '--format=csv,noheader'],text=True).strip()
        if any(int(pid)!=os.getpid() for pid in busy.splitlines() if pid.strip()):
            raise RuntimeError('GPU occupied by another process; refusing to compete')
        previous=os.sched_getaffinity(0)
        cpus=sorted(previous)[:cores]
        os.sched_setaffinity(0,cpus)
        allocation=dict(coordinator_pid=os.getpid(),cpu_set=cpus,gpus=1,started=time.time())
        folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/'allocation.json',allocation)
        try:
            yield allocation
        finally:
            os.sched_setaffinity(0,previous)
