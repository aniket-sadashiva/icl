"""Single-host coordination. File locks are released by the kernel on process death.

All collaborators must use the same local artifact root. This is deliberately not
an NFS/multi-host scheduler. Locks prevent duplicate runs and serialize this
project's compute; unrelated host workloads are outside this registry.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import time


def artifact_root():
    return Path(os.environ.get('ICL_ARTIFACT_ROOT', 'artifacts')).resolve()


@contextlib.contextmanager
def lease(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Already claimed: {path}') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def record(root, run_id, status, details):
    with sqlite3.connect(root / 'registry.sqlite', timeout=30) as db:
        db.execute('CREATE TABLE IF NOT EXISTS runs '
                   '(id TEXT PRIMARY KEY, status TEXT, updated REAL, details TEXT)')
        db.execute('INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?)',
                   (run_id, status, time.time(), json.dumps(details)))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
