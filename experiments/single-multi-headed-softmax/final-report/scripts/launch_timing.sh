#!/bin/bash
# E5 timing:  ./launch_timing.sh <cuda|cpu> <output json> [timing.py options]
# On the GPU: run with no other process on the card (stop our MPS daemon first, so this process gets its own context).
set -e
C=/scratch/aniketsadashiva/icl-optimizer-study/final-revision-20261211
cd /scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
exec /scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python -u "$C/scripts/timing.py" "$@"
