#!/usr/bin/env bash
set -euo pipefail
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONPYCACHEPREFIX="$TMPDIR/icl-2208.01066/pycache"
export MPLCONFIGDIR="$TMPDIR/icl-2208.01066/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/icl-2208.01066/inductor"
export TRITON_CACHE_DIR="$TMPDIR/icl-2208.01066/triton"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "$TMPDIR/icl-2208.01066"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -u -m icl.run_linear "$@"
