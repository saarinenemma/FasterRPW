#!/usr/bin/env bash
# ==============================================================================
# FILE: experiments/jobs/local_8_bin_scaling.sh
# PURPOSE:
#   Local runner for RPW_Bin vs. RPW_Pruned fine-delta scaling benchmark.
#   Enforces single-threaded BLAS parity and logs output to results/logs/.
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_bin_scaling.py
#   - experiments/plot_bin_scaling.py
#
# REFERENCED BY:
#   - CONTRIBUTING.md
#
# ENTRY POINT / MAIN API:
#   bash experiments/jobs/local_8_bin_scaling.sh [extra_python_args...]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p results/logs
STAMP="$(date +%Y-%m-%d-%H-%M)"
SCRIPT_NAME="exp_bin_scaling.py"
SUITE_ARGS="--suite delta"
LOG_FILE="results/logs/local_8_bin_scaling_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START ${SCRIPT_NAME} ${SUITE_ARGS} --heap=${JVM_HEAP}" | tee -a "$LOG_FILE"
python -u "experiments/${SCRIPT_NAME}" ${SUITE_ARGS} --heap="${JVM_HEAP}" "$@" 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
if [ "$RC" -eq 0 ]; then
    python -u "experiments/plot_bin_scaling.py" 2>&1 | tee -a "$LOG_FILE"
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END ${SCRIPT_NAME} (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
