#!/bin/bash
# E4 on armada1 (idle on 2026-12-11; its /scratch took ~2 s per file operation, so runs write to local disk under
# /var/tmp and are copied back to results/cpu-hybrid afterwards, as the batch-bracket study did).
#   ./launch_cpu_hybrid.sh identity-check            ./launch_cpu_hybrid.sh run 9
set -e
C=/scratch/aniketsadashiva/icl-optimizer-study/final-revision-20261211
L=/var/tmp/aniketsadashiva-icl-final/cpu-hybrid
mkdir -p "$L"
cd /scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
command=$1; shift
exec /scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python -u "$C/scripts/hybrid_control.py" "$command" "$L" "$@"
