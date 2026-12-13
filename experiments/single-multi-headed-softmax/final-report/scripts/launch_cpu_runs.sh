#!/bin/bash
# CPU runs of E1/E3 (logs/DEVIATIONS.md 2026-12-11 16:30), writing to local disk (copied back to results/cpu-sweeps):
#   ./launch_cpu_runs.sh <block> <processes> [cpu_runs.py options]
set -e
C=/scratch/aniketsadashiva/icl-optimizer-study/final-revision-20261211
L=/var/tmp/aniketsadashiva-icl-final/cpu-sweeps
mkdir -p "$L"
cd /scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
block=$1; processes=$2; shift 2
exec /scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python -u "$C/scripts/cpu_runs.py" run "$block" "$L" "$processes" "$@"
