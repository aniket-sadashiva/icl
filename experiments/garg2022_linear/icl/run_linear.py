"""Resumable linear training, milestone evaluation, full shift suite, and report."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from .analyze import analyze
from .config import Config
from .evaluate import evaluate
from .io import atomic_json, load_checkpoint
from .report import report
from .tasks import SHIFTS
from .train import train


def run(root, config_path, device='cuda'):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'pipeline.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This results directory already has a running pipeline')
        config = Config.read(config_path)
        if config.task != 'linear' or config.steps != 500_000 or config.dimension != 20:
            raise ValueError('This pipeline is specifically the 500k-step d=20 linear experiment')
        run_dir = root / 'training'
        checkpoint = run_dir / 'checkpoint_latest.pt'
        started = time.time()

        def status(state, detail):
            atomic_json(root / 'suite_status.json', {'status': state, 'detail': detail,
                        'pid': os.getpid(), 'started_unix': started, 'updated_unix': time.time(),
                        'config': asdict(config)})
            report(root)

        try:
            step = 0
            if checkpoint.exists():
                saved = load_checkpoint(checkpoint)
                if saved['config'] != asdict(config):
                    raise ValueError('Requested configuration differs from the existing checkpoint')
                step = saved['step']
            for target in (10_000, 50_000, 100_000, 250_000, 500_000):
                if step < target:
                    status('training', f'Training from {step:,} to {target:,} of 500,000 updates.')
                    finished = train(config, run_dir, device=device, resume=checkpoint.exists(), stop_after=target - step)
                    state = load_checkpoint(checkpoint)
                    step = state['step']
                    if step < target:
                        status('interrupted', f'Stopped at step {step:,}; rerun the same command to resume.')
                        return
                    if target == 500_000 and not finished:
                        raise RuntimeError('Training did not complete its declared budget')
                    milestone = run_dir / f'checkpoint_step_{target}.pt'
                    if not milestone.exists():
                        shutil.copy2(checkpoint, milestone)
                eval_dir = root / 'evaluations' / f'step_{target}'
                if step == target and not (eval_dir / 'iid.json').exists():
                    status('evaluating', f'IID evaluation at step {target:,}.')
                    evaluate(checkpoint, eval_dir, device=device, shifts=('iid',))
                    report(root)
            final_eval = root / 'evaluations' / 'step_500000'
            remaining = [s for s in SHIFTS if not (final_eval / (s.replace(':', '_') + '.json')).exists()]
            if remaining:
                status('evaluating', 'Evaluating all linear distribution shifts.')
                evaluate(checkpoint, final_eval, device=device, shifts=remaining)
            if not (root / 'analysis' / 'linearity.json').exists():
                status('analyzing', 'Computing query gradients and function visualizations.')
                analyze(checkpoint, root / 'analysis', device=device)
            status('complete', '500,000 updates, held-out learning curves, all specified shifts, and gradient probes completed.')
        except BaseException as error:
            status('failed', f'{type(error).__name__}: {error}; rerun the same command after fixing the cause.')
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='results/linear_seed0')
    parser.add_argument('--config', default='configs/linear.json')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.output, args.config, args.device)
