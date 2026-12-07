#!/usr/bin/env bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"
# Local <=15-minute benchmark runner for exp_k_sensitivity.py
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx8g}"
mkdir -p results/logs results/plots
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/local_6_k_sensitivity_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START exp_k_sensitivity.py --suite local --heap=-Xmx8g" | tee -a "$LOG_FILE"
python -u "experiments/exp_k_sensitivity.py" --suite local --heap=-Xmx8g 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
if [ "$RC" -eq 0 ]; then
    python -u "experiments/plot_k_sensitivity.py" 2>&1 | tee -a "$LOG_FILE"
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END exp_k_sensitivity.py (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
