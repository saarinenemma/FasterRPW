#!/usr/bin/env bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"
# Local <=1-hour benchmark runner for exp_p_scaling_limit.py
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
mkdir -p results/logs
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/local_3_p_scaling_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START exp_p_scaling_limit.py --suite comparison comparison-uniform pruned --heap=-Xmx12g" | tee -a "$LOG_FILE"
python -u "experiments/exp_p_scaling_limit.py" --suite comparison comparison-uniform pruned --heap=-Xmx12g 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END exp_p_scaling_limit.py (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
