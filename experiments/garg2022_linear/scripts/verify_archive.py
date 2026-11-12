"""Verify the archived payloads and statistics without retraining a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--checkpoints', action='store_true', help='Also hash Git LFS checkpoint payloads')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / 'ARTIFACTS.json').read_text())
    checked = skipped = 0
    for row in manifest['files']:
        path = root / row['path']
        if path.suffix == '.pt' and not args.checkpoints:
            skipped += 1
            continue
        assert path.is_file(), f'Missing file: {path}'
        assert path.stat().st_size == row['bytes'], f'Wrong size: {path}; retrieve LFS payloads if needed'
        assert digest(path) == row['sha256'], f'Checksum mismatch: {path}'
        checked += 1
    print(f'Checksums: {checked} verified; {skipped} checkpoints skipped', flush=True)

    reports = distributions = 0
    error_paths = [root / row['path'] for row in manifest['files']
                   if row['path'].endswith('_errors.npz')]
    for path in sorted(error_paths):
        report = json.loads(path.with_name(path.name.replace('_errors.npz', '.json')).read_text())
        expected_keys = set()
        with np.load(path, allow_pickle=False) as arrays:
            for row in report['rows']:
                k = row['context']
                names = list(row['estimators'])
                keys = [f'{name}__k{k}' for name in names]
                expected_keys.update(keys)
                errors = np.stack([arrays[key] for key in keys])
                assert errors.ndim == 2 and np.isfinite(errors).all(), str(path)
                assert (errors >= 0).all(), str(path)
                np.testing.assert_allclose(errors.mean(axis=1),
                    [row['estimators'][name]['mean'] for name in names], rtol=1e-12, atol=1e-14)
                assert all(errors.shape[1] == row['estimators'][name]['prompts'] for name in names)
                rng = np.random.default_rng(report['seed'] + k)
                trials = report['bootstrap_trials']
                means = []
                for start in range(0, trials, 100):
                    indices = rng.integers(errors.shape[1], size=(min(100, trials-start), errors.shape[1]))
                    means.append(errors[:, indices].mean(axis=-1))
                intervals = np.quantile(np.concatenate(means, axis=1), [0.05, 0.95], axis=1)
                for index, name in enumerate(names):
                    stats = row['estimators'][name]
                    np.testing.assert_allclose(intervals[:, index],
                        [stats['ci90_low'], stats['ci90_high']], rtol=1e-12, atol=1e-14)
                distributions += len(names)
            assert set(arrays.files) == expected_keys, f'Unexpected/missing error arrays: {path}'
        reports += 1
    print(f'Statistics: {reports} evaluation archives; {distributions} means and 90% intervals verified', flush=True)


if __name__ == '__main__':
    main()
