#!/usr/bin/env bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"
# Local <=1-hour benchmark runner for benchmark_extended_suites.py
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
mkdir -p results/logs
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/local_2_extended_${STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] START benchmark_extended_suites.py --suite uniform normal adversarial mnist --heap=-Xmx12g" | tee -a "$LOG_FILE"
python -u "experiments/benchmark_extended_suites.py" --suite uniform normal adversarial mnist --heap=-Xmx12g 2>&1 | tee -a "$LOG_FILE"
RC=${PIPESTATUS[0]}
echo "[$(date '+%Y-%m-%d %H:%M:%S')] END benchmark_extended_suites.py (rc=$RC)" | tee -a "$LOG_FILE"
exit "$RC"
