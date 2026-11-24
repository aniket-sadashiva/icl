"""Background queue: wait for the shared GPU, then run pilot and gated axes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from icl.registry import artifact_root, atomic_json, lease
from .study import resolve, run_phase

POLL_SECONDS = 30


def _live_worker(pid: int) -> bool:
    """Avoid treating a reused PID as an existing study worker."""
    command = Path(f"/proc/{pid}/cmdline")
    try:
        return b"icl.softmax_onset.queue" in command.read_bytes()
    except FileNotFoundError:
        return False


def start() -> dict:
    """Launch exactly one detached, noncomputing GPU waiter for this study."""
    if not os.environ.get("ICL_ARTIFACT_ROOT"):
        raise RuntimeError("Set ICL_ARTIFACT_ROOT to the shared absolute artifact directory")
    root = artifact_root()
    folder = root / "softmax-onset"
    folder.mkdir(parents=True, exist_ok=True)
    resolve()  # validate frozen source and manifest before spawning
    with lease(folder / "launcher.lock"):
        pid_path = folder / "queue.json"
        if pid_path.exists():
            old = json.loads(pid_path.read_text())
            if _live_worker(old["pid"]):
                return old
        log = folder / "queue.log"
        environment = os.environ | {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                    "OPENBLAS_NUM_THREADS": "4",
                                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        with log.open("a") as handle:
            process = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_onset.queue"],
                                       cwd=Path(__file__).resolve().parents[3], env=environment,
                                       stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        result = dict(pid=process.pid, log=str(log), artifact_root=str(root))
        atomic_json(pid_path, result)
        return result


def _gpu_pids() -> list[int]:
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                      "--format=csv,noheader"], text=True)
    return [int(line) for line in output.splitlines()
            if line.strip() and int(line) != os.getpid()]


def work() -> None:
    """Wait without GPU allocation; each phase obtains its own shared lease."""
    root = artifact_root()
    folder = root / "softmax-onset"
    with lease(folder / "launch.lock"):
        for phase in ("pilot", "axes"):
            while True:
                busy = _gpu_pids()
                if busy:
                    atomic_json(folder / "queue-state.json",
                                dict(phase=phase, status="waiting_for_gpu", pids=busy,
                                     checked=time.time()))
                    time.sleep(POLL_SECONDS)
                    continue
                try:
                    atomic_json(folder / "queue-state.json",
                                dict(phase=phase, status="running", pid=os.getpid(),
                                     started=time.time()))
                    run_phase(phase)
                    break
                except RuntimeError as error:
                    # The resource may have been claimed between the poll and
                    # reservation. All other failures must stop the queue.
                    message = str(error)
                    if "GPU occupied by another process" not in message and \
                            "Already claimed:" not in message:
                        raise
                    atomic_json(folder / "queue-state.json",
                                dict(phase=phase, status="waiting_for_gpu",
                                     reason=message, checked=time.time()))
                    time.sleep(POLL_SECONDS)
        atomic_json(folder / "queue-state.json",
                    dict(phase="axes", status="completed", finished=time.time()))


if __name__ == "__main__":
    try:
        work()
    except BaseException as error:
        root = artifact_root()
        atomic_json(root / "softmax-onset" / "queue-state.json",
                    dict(status="failed", error=repr(error), stopped=time.time()))
        raise
