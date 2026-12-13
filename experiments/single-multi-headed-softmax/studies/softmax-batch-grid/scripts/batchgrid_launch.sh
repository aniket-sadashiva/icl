#!/bin/bash
# Keep this host's batch-grid supervisor running: restart it after a crash, stop when it finishes (exit 0)
# or stops on purpose (exit 3, "NEEDS ATTENTION" in the log).
# usage: batchgrid_launch.sh <results folder> [smoke-test plan]
ROOT=$1
PLAN=$2
cd /var/tmp/aniketsadashiva-icl/study || exit 1
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ICL_BATCH_ROOT="$ROOT"
[ -n "$PLAN" ] && export ICL_BATCH_PLAN="$PLAN"
mkdir -p "$ROOT"
LOG="$ROOT/supervise-$(hostname -s).log"
while true; do
  /var/tmp/aniketsadashiva-icl/env/bin/python -u -m icl.softmax_conditioning.batchgrid supervise >> "$LOG" 2>&1
  rc=$?
  echo "$(date '+%m-%d %H:%M:%S') $(hostname -s) supervisor exited with code $rc" >> "$LOG"
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 3 ]; then break; fi
  sleep 60
done
