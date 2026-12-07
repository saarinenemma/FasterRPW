#!/usr/bin/env bash
# ==============================================================================
# FILE: experiments/jobs/local_7_external.sh
# PURPOSE:
#   Local <=1-hour benchmark runner for experiments/exp_external_baselines.py.
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_external_baselines.py
#
# REFERENCED BY:
#   - CONTRIBUTING.md
#
# ENTRY POINT / MAIN API:
#   bash experiments/jobs/local_7_external.sh [extra_python_args...]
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
LOG_FILE="results/logs/local_7_external_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START exp_external_baselines.py --suite outliers highp --heap=${JVM_HEAP}" | tee -a "$LOG_FILE"
python -u "experiments/exp_external_baselines.py" --suite outliers highp --heap="${JVM_HEAP}" "$@" 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END exp_external_baselines.py (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"