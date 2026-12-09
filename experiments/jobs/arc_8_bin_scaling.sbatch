#!/bin/bash
#SBATCH --job-name=rpw_bin
#SBATCH --partition=turin
#SBATCH --output=slurm_rpw_bin_%j.out
#SBATCH --error=slurm_rpw_bin_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00

# ==============================================================================
# FILE: experiments/jobs/arc_8_bin_scaling.sbatch
# PURPOSE:
#   NCSU ARC Slurm batch runner for exp_bin_scaling.py (RPW_Bin vs RPW_Pruned
#   across fine delta, outliers, and high-p regimes).
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_bin_scaling.py
#   - experiments/plot_bin_scaling.py
#
# REFERENCED BY:
#   - CONTRIBUTING.md
#   - experiments/jobs/submit_all_arc.sh
#
# ENTRY POINT / MAIN API:
#   cd ~/FasterRPWExpanded && sbatch experiments/jobs/arc_8_bin_scaling.sbatch
# ==============================================================================

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ -d "/mnt/beegfs" ] && [ -n "${USER:-}" ]; then
    OUT_BASE="/mnt/beegfs/$USER/FasterRPWExpanded/results"
    mkdir -p "$OUT_BASE/logs" "$OUT_BASE/figures" "$OUT_BASE/plots"
    [ ! -e "results" ] && ln -s "$OUT_BASE" results
else
    OUT_BASE="results"
    mkdir -p "$OUT_BASE/logs" "$OUT_BASE/figures" "$OUT_BASE/plots"
fi

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export JVM_HEAP="${JVM_HEAP:--Xmx24g}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

STAMP="$(date +%Y-%m-%d-%H-%M)"
SCRIPT_NAME="exp_bin_scaling.py"
LOG_FILE="$OUT_BASE/logs/rpw_bin_${SLURM_JOB_ID:-$STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host=$(hostname) JobID=${SLURM_JOB_ID:-interactive} Out=$OUT_BASE START ${SCRIPT_NAME}" | tee -a "$LOG_FILE"
python -u "experiments/${SCRIPT_NAME}" --suite all --heap="$JVM_HEAP" 2>&1 | tee -a "$LOG_FILE"
python -u "experiments/plot_bin_scaling.py" 2>&1 | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${SCRIPT_NAME}" | tee -a "$LOG_FILE"
