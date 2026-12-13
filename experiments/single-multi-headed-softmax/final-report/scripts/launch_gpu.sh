#!/bin/bash
# GPU runs on armada-fpga (its A100 was free on 2026-12-11; armada's A100 was in use by another user's jobs).
#   ./launch_gpu.sh <stages> <processes> [gpu_runs.py options]     e.g. ./launch_gpu.sh e3scan+e1 20 --stagger 15
# Starts this user's private CUDA MPS daemon (pipe folder mode 700 in /tmp, as on armada: see
# icl-optimizer-study/conditioning-sweep-20261122/hp-sweep-20261123/MPS.md) so our runs share the GPU side by side;
# other users' programs never connect to it. Stop it afterwards with:
#   echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/aniketsadashiva-mps/pipe nvidia-cuda-mps-control
set -e
C=/scratch/aniketsadashiva/icl-optimizer-study/final-revision-20261211
export CUDA_MPS_PIPE_DIRECTORY=/tmp/aniketsadashiva-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/aniketsadashiva-mps/log
if ! pgrep -u "$(id -un)" -f "nvidia-cuda-mps-control -d" >/dev/null; then   # comm names are cut to 15 chars, so match -f
    mkdir -p /tmp/aniketsadashiva-mps && chmod 700 /tmp/aniketsadashiva-mps
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
fi
cd /scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
exec /scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python -u "$C/scripts/gpu_runs.py" run "$@"
