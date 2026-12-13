"""E5 (../PROTOCOL.md): cost per update of each optimizer (reviewer 2).

  python timing.py <cuda|cpu> <output json> [--warmup W] [--steps S] [--repeats R]

For each optimizer at its kappa = 1, batch-64 setting and (d, N) in {(20, 40), (64, 40)}: the run's network and optimizer
come from core.setup on the scaling job (batchgrid.job(..., "scaling")), and each timed update is the same code as
batchtrain.train's training step (fresh prompts from the run's data seed, forward, loss, backward, optimizer step),
without evaluations. GPU timings are synchronized at the start and end of each repeat. Floating-point operations of one
forward+backward and of one optimizer step come from torch.utils.flop_counter (matrix products only; the element-wise
work of Adam and SGD is not counted). Run from the study tree with PYTHONPATH=src; on the GPU, run it alone.
"""
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import core

SETTINGS = {"muon": dict(lr=0.03, momentum=0.2, aux_lr=1e-5, batch_size=64),
            "adam": dict(lr=3e-4, beta1=0.6, beta2=0.9999, batch_size=64),
            "sgd": dict(lr=0.01, momentum=0.95, batch_size=64)}
SHAPES = [(20, 40), (64, 40)]


def step_fn(run, batch):
    def step(t):
        run.network.train()
        z, y, _ = core.prompts(batch, run.n, run.d, run.seeds["data_seed"] + t, run.device, run.kappa, run.rotate)
        run.optimizer.zero_grad(set_to_none=True)
        loss = .5 * (run.network(z) - y).square().mean() / run.d
        loss.backward()
        run.optimizer.step()
    return step


def flops(run, batch):
    z, y, _ = core.prompts(batch, run.n, run.d, run.seeds["data_seed"], run.device, run.kappa, run.rotate)
    run.optimizer.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as counter:
        loss = .5 * (run.network(z) - y).square().mean() / run.d
        loss.backward()
    model = counter.get_total_flops()
    with FlopCounterMode(display=False) as counter:
        run.optimizer.step()
    return model, counter.get_total_flops()


def main():
    args = sys.argv[1:]
    def option(name, default):
        if name in args:
            i = args.index(name)
            value = args[i + 1]
            del args[i:i + 2]
            return int(value)
        return default
    device, out = args[0], Path(args[1])
    warmup = option("--warmup", 300 if device == "cuda" else 50)
    steps = option("--steps", 2000 if device == "cuda" else 500)
    repeats = option("--repeats", 3)
    gpu_others = None
    if device == "cuda":
        gpu_others = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                                    capture_output=True, text=True).stdout.strip()
    results = []
    for d, n in SHAPES:
        for opt in ("sgd", "adam", "muon"):
            job = G.job(1, opt, SETTINGS[opt], 10, "scaling", d=d, n=n)
            run = core.setup(job, device)
            run.seeds["data_seed"] = 10_000_000 + 10 * (job["data_stride"] + 1)   # batchtrain.data_seed(10, stride)
            torch.set_num_threads(job["threads"])
            step = step_fn(run, job["batch_size"])
            model_flops, opt_flops = flops(run, job["batch_size"])
            for t in range(warmup):
                step(t)
            per_repeat = []
            for r in range(repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                began = time.perf_counter()
                for t in range(steps):
                    step(warmup + r * steps + t)
                if device == "cuda":
                    torch.cuda.synchronize()
                per_repeat.append(1000 * (time.perf_counter() - began) / steps)
            row = dict(device=device, d=d, N=n, optimizer=opt, ms_per_update=statistics.median(per_repeat),
                       repeats=per_repeat, warmup=warmup, steps=steps, flops_forward_backward=model_flops,
                       flops_optimizer_step=opt_flops, load=os.getloadavg(), threads=torch.get_num_threads())
            print(json.dumps(row), flush=True)
            results.append(row)
            del run
    meta = dict(host=socket.gethostname(), torch=torch.__version__,
                device_name=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                cpu=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None),
                gpu_processes_at_start=gpu_others, command=" ".join([sys.executable] + sys.argv),
                finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(meta=meta, results=results), indent=1))


if __name__ == "__main__":
    main()
