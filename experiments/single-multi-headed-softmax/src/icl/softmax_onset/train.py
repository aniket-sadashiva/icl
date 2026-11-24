"""Restartable one-run training under the shared single-GPU reservation."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import torch
from icl.registry import artifact_root, atomic_json, lease, record
from .data import prompts, bayes_query, evaluate
from .model import SoftmaxRegressor

REPO = Path(__file__).resolve().parents[3]


def identity(config: dict) -> tuple[str, dict]:
    """Include all training sources and frozen settings in the run ID."""
    files = [REPO / f"src/icl/softmax_onset/{name}.py"
             for name in ("model", "data", "train")]
    files += [REPO / "src/icl/registry.py", REPO / "src/icl/experiments/resources.py"]
    files += [REPO / "third_party/Muon/muon.py"]
    source = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files}
    spec = dict(schema=1, config=config, source_hashes=source,
                lock_sha256=hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest())
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return key, spec


def optimizer_for(network: SoftmaxRegressor, spec: dict):
    """No decay; Muon uses the pinned five-step NS update on hidden matrices."""
    name, rate = spec["name"], spec["lr"]
    if name == "sgd":
        return torch.optim.SGD(network.parameters(), lr=rate, momentum=0)
    if name == "adam":
        return torch.optim.Adam(network.parameters(), lr=rate, betas=(.9, .999), eps=1e-8)
    if name == "muon":
        location = REPO / "third_party/Muon/muon.py"
        module = importlib.util.spec_from_file_location("pinned_softmax_muon", location)
        loaded = importlib.util.module_from_spec(module)
        module.loader.exec_module(loaded)
        hidden = [network.query.weight, network.key.weight,
                  network.value.weight, network.output.weight]
        auxiliary = [network.read_in.weight, network.read_out.weight]
        groups = [dict(params=hidden, use_muon=True, lr=rate, momentum=.95, weight_decay=0),
                  dict(params=auxiliary, use_muon=False, lr=spec["aux_lr"],
                       betas=(.9, .95), eps=1e-8, weight_decay=0)]
        return loaded.SingleDeviceMuonWithAuxAdam(groups)
    raise ValueError(name)


def _checkpoint(path: Path, network, optimizer, step: int) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=network.state_dict(), optimizer=optimizer.state_dict(),
                    step=step), temporary)
    temporary.replace(path)


def run(config: dict, reservation: dict, stop_after: int | None = None) -> Path:
    """Train one ID regression recipe; `step` counts completed minibatch updates."""
    if reservation["coordinator_pid"] != os.getpid():
        raise RuntimeError("Missing shared compute reservation")
    if not os.sched_getaffinity(0) <= set(reservation["cpu_set"]):
        raise RuntimeError("Exceeded CPU allocation")
    if config["device"] == "cuda" and reservation["gpus"] != 1:
        raise RuntimeError("GPU not reserved")
    torch.set_num_threads(config["cores"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    key, spec = identity(config)
    root = artifact_root()
    folder = root / "runs" / key
    folder.mkdir(parents=True, exist_ok=True)
    with lease(folder / "claim.lock"):
        if (folder / "summary.json").exists() or (folder / "diverged.json").exists():
            return folder
        recorded = folder / "training.json"
        if recorded.exists() and json.loads(recorded.read_text()) != spec:
            raise RuntimeError("Run identity changed")
        atomic_json(recorded, spec)
        c = config
        network = SoftmaxRegressor(c["d"], c["width"], c["heads"],
                                   c["init"], c["model_seed"]).to(c["device"])
        optimizer = optimizer_for(network, c["optimizer"])
        checkpoint = folder / "latest.pt"
        start = 0
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location=c["device"], weights_only=False)
            network.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start = saved["step"]
        if stop_after is not None and stop_after < 0:
            raise ValueError("stop_after must be nonnegative")
        end = c["steps"] if stop_after is None else min(c["steps"], start + stop_after)
        evaluation, target, weights = prompts(c["evaluation_prompts"], c["N"], c["d"],
                                              c["evaluation_seed"], c["device"])
        oracle = bayes_query(evaluation, weights)
        del weights
        record(root, key, "running", dict(study="softmax-onset", path=str(folder)))
        last_logged = -1
        log_path = folder / "metrics.jsonl"
        if log_path.exists():
            with log_path.open() as handle:
                for line in handle:
                    last_logged = json.loads(line)["step"]
        values = json.loads((folder / "progress.json").read_text()) if last_logged >= 0 else None
        began = time.monotonic()
        try:
            for step in range(start, end + 1):
                should_measure = step == 0 or step == end or step % c["eval_every"] == 0
                if should_measure and step > last_logged:
                    network.eval()
                    with torch.no_grad():
                        values = evaluate(network, evaluation, target, oracle)
                    values.update(step=step, processed_prompts=step * c["batch_size"],
                                  seconds=time.monotonic() - began)
                    if not all(__import__("math").isfinite(values[k])
                               for k in ("normalized_mse", "learned_fraction", "label_effect")):
                        raise FloatingPointError("Nonfinite validation metric")
                    with log_path.open("a") as handle:
                        handle.write(json.dumps(values, allow_nan=False) + "\n")
                    atomic_json(folder / "progress.json", values)
                    last_logged = step
                    _checkpoint(checkpoint, network, optimizer, step)
                    if values["normalized_mse"] > 50:
                        raise FloatingPointError("Validation diverged")
                if step == end:
                    break
                network.train()
                prompt, answer, _ = prompts(c["batch_size"], c["N"], c["d"],
                                            c["data_seed"] + step, c["device"])
                optimizer.zero_grad(set_to_none=True)
                loss = .5 * (network(prompt) - answer).square().mean() / c["d"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
            if end == c["steps"]:
                atomic_json(folder / "summary.json", values | dict(run_id=key))
                record(root, key, "completed", dict(step=end, path=str(folder)))
            else:
                record(root, key, "interrupted", dict(step=end, path=str(folder)))
        except FloatingPointError as error:
            atomic_json(folder / "diverged.json", dict(step=step, error=str(error)))
            record(root, key, "diverged", dict(step=step, path=str(folder)))
        except BaseException as error:
            record(root, key, "failed", dict(step=step, error=repr(error), path=str(folder)))
            raise
        return folder
