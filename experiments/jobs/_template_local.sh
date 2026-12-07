#!/usr/bin/env bash
# ==============================================================================
# FILE: experiments/jobs/_template_local.sh
# PURPOSE:
#   Canonical local <=1-hour benchmark runner template. Enforces single-threaded
#   BLAS parity (OMP/MKL=1), logs stdout/stderr to results/logs/, and propagates
#   the Python exit code via PIPESTATUS[0].
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_<topic>.py
#
# REFERENCED BY:
#   - CONTRIBUTING.md
#
# ENTRY POINT / MAIN API:
#   bash experiments/jobs/_template_local.sh [extra_python_args...]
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
SCRIPT_NAME="exp_<topic>.py"
SUITE_ARGS="--suite default"
LOG_FILE="results/logs/local_<num>_<topic>_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START ${SCRIPT_NAME} ${SUITE_ARGS} --heap=${JVM_HEAP}" | tee -a "$LOG_FILE"
python -u "experiments/${SCRIPT_NAME}" ${SUITE_ARGS} --heap="${JVM_HEAP}" "$@" 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END ${SCRIPT_NAME} (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
# POST-CREATION CHECKLIST:
#   1. Update REFERENCED BY in experiments/exp_<topic>.py to include this runner.
#   2. Register arc_<num>_<topic>.sbatch in experiments/jobs/submit_all_arc.sh.
#   3. Register a quick smoke run in tests/test_experiments_smoke.py and run it.
#   4. Update web/portalContent.json with the experiment design and results.
