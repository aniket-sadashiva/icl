"""Resume the validated input-initialization variant with the full linear suite."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--source', default='results/investigation_20261109/curriculum_input_default_10k',
                        help='10k checkpoint directory, absolute or relative to --repo')
    parser.add_argument('--output', default='runs/linear_input_default_seed0',
                        help='Run directory, absolute or relative to --repo')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from icl.config import Config
    from icl.io import atomic_json, load_checkpoint
    pipeline = importlib.import_module('icl.run_linear')
    training = importlib.import_module('icl.train')

    source = repo / args.source
    root = repo / args.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = root / 'EXPERIMENT.json'
        checkpoint = root / 'training/checkpoint_latest.pt'
        expected_tag = 'Only read_in initialization changed to nn.Linear defaults, seed 9281; paper curriculum unchanged.'
        if not manifest_path.exists():
            if checkpoint.exists():
                raise RuntimeError('Checkpoint exists without provenance; refusing to overwrite it')
            state = load_checkpoint(source / 'checkpoint_latest.pt')
            config = Config.read(repo / 'configs/linear.json')
            assert state['step'] == 10000, state['step']
            assert state['config'] == asdict(config)
            assert state.get('diagnostic_variant') == expected_tag
            assert state['optimizer']['state']
            assert all(int(s['step']) == 10000 for s in state['optimizer']['state'].values())
            assert all(g['lr'] == 1e-4 for g in state['optimizer']['param_groups'])
            assert all(k in state for k in ('data_rng', 'cpu_rng', 'cuda_rng'))
            (root / 'training').mkdir(exist_ok=True)
            for name in ('checkpoint_latest.pt', 'config.json', 'environment.json', 'train.jsonl'):
                shutil.copy2(source / name, root / 'training' / name)
            source_hash = sha256(source / 'checkpoint_latest.pt')
            assert sha256(checkpoint) == source_hash
            shutil.copy2(checkpoint, root / 'training/checkpoint_step_10000.pt')
            config.write(root / 'config.json')
            manifest = {
                'experiment_id': 'linear_input_default_seed0',
                'variant': 'input_default', 'diagnostic_variant': expected_tag,
                'projection_seed': 9281, 'training_seed': 0,
                'source_checkpoint': str(source / 'checkpoint_latest.pt'),
                'source_checkpoint_sha256': source_hash, 'resumed_from_step': 10000,
                'target_steps': 500000, 'created_unix': time.time(),
                'initialization': {
                    'read_in': 'torch.nn.Linear(20, 256) default weight and bias initialization, seed 9281',
                    'backbone_and_read_out': 'Unchanged from the original experiment',
                    'protocol_override': 'Replaces only the numeric input projection initialization assumption in PROTOCOL.md',
                },
                'source_experiment': json.loads((source / 'EXPERIMENT.json').read_text()),
                'source_hashes': {name: sha256(repo / name) for name in
                    ('icl/model.py', 'icl/train.py', 'icl/run_linear.py', 'icl/evaluate.py', 'icl/analyze.py')},
                'runtime_log': 'stdout/stderr; redirect to a file when launching',
                'scope': 'One seed, standard d=20 linear regression, original 500k budget and curriculum; full IID, shifts and gradient analyses.',
            }
            atomic_json(manifest_path, manifest)
        manifest = json.loads(manifest_path.read_text())
        assert manifest['experiment_id'] == 'linear_input_default_seed0'
        state = load_checkpoint(checkpoint)
        assert state.get('diagnostic_variant') == expected_tag
        assert state['config'] == asdict(Config.read(root / 'config.json'))
        assert 10000 <= state['step'] <= 500000
        print(json.dumps({'preflight': 'passed', 'checkpoint_step': state['step'],
                          'root': str(root), 'source_sha256': manifest['source_checkpoint_sha256'],
                          'optimizer_steps': sorted({int(s['step']) for s in state['optimizer']['state'].values()})}), flush=True)
        del state
        if args.prepare_only:
            return

        original_save = training.save_checkpoint
        def save_with_provenance(path, state):
            state['diagnostic_variant'] = expected_tag
            state['experiment_id'] = manifest['experiment_id']
            state['initialization'] = manifest['initialization']
            state['source_checkpoint_sha256'] = manifest['source_checkpoint_sha256']
            original_save(path, state)
        training.save_checkpoint = save_with_provenance

        original_report = pipeline.report
        def report_with_provenance(output):
            original_report(output)
            path = Path(output) / 'REPORT.md'
            text = path.read_text()
            title, rest = text.split('\n', 1)
            note = ('\n\n**Experiment: default input-projection initialization, seed 9281.** '
                    'Continued from the validated 10,000-step checkpoint with model, Adam, and RNG states restored. '
                    'The input adapter uses PyTorch Linear defaults; this overrides the input-initialization assumption '
                    'in PROTOCOL.md. Backbone, output projection, curriculum, learning rate, and total update budget '
                    'are unchanged. See [EXPERIMENT.json](EXPERIMENT.json) for provenance.\n')
            path.write_text(title + note + rest)
        pipeline.report = report_with_provenance

        original_evaluate = pipeline.evaluate
        def evaluate_with_provenance(checkpoint_path, output, **kwargs):
            original_evaluate(checkpoint_path, output, **kwargs)
            for path in Path(output).glob('*.json'):
                result = json.loads(path.read_text())
                result['experiment_id'] = manifest['experiment_id']
                result['initialization'] = manifest['initialization']
                atomic_json(path, result)
        pipeline.evaluate = evaluate_with_provenance
        (root / 'pipeline.pid').write_text(str(os.getpid()) + '\n')
        pipeline.run(root, root / 'config.json', device='cuda')


if __name__ == '__main__':
    main()
