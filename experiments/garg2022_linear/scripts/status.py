#!/usr/bin/env python3
"""Read experiment status without importing PyTorch."""
import argparse
import json
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument('root', nargs='?', default='results/linear_seed0')
args = parser.parse_args()
root = Path(args.root)
suite = root / 'suite_status.json'
if suite.exists():
    data = json.loads(suite.read_text())
    print(f"Pipeline: {data['status']} (PID {data['pid']})")
    try:
        os.kill(data['pid'], 0)
        print('Process is present.')
    except ProcessLookupError:
        print('Process is no longer present. Check the log before resuming.')
    print(data['detail'])
status = root / 'training' / 'status.json'
if status.exists():
    data = json.loads(status.read_text())
    print(f"Training: {data['status']}, update {data['step']:,}")
    if 'remaining_hours' in data:
        print(f"Recent speed: {data['seconds_per_step']:.4f} s/update")
        print(f"Approximate training remaining: {data['remaining_hours']:.2f} hours (current context length)")
    print(f"Status age: {time.time() - data['updated_unix']:.0f} seconds")
if not suite.exists() and not status.exists():
    print('No run has started in this directory.')
