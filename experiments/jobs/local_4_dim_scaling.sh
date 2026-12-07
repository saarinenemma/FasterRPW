#!/usr/bin/env bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"
# Local <=1-hour benchmark runner for exp_dimension_scaling.py
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
mkdir -p results/logs
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/local_4_dim_scaling_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START exp_dimension_scaling.py --suite ambient intrinsic noise --heap=-Xmx12g" | tee -a "$LOG_FILE"
python -u "experiments/exp_dimension_scaling.py" --suite ambient intrinsic noise --heap=-Xmx12g 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END exp_dimension_scaling.py (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
