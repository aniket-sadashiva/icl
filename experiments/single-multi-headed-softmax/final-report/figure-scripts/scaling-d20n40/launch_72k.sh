#!/bin/bash
T=/scratch/aniketsadashiva/tmp/scaling-d20n40
. /scratch/aniketsadashiva/icl-optimizer-study/conditioning-sweep-20261122/hp-sweep-20261123/mps-armada.env
cd /scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
exec /scratch/aniketsadashiva/icl-optimizer-study/.venv/bin/python -u $T/scaling_d20.py run $T/results-72k 30 --steps 72000
