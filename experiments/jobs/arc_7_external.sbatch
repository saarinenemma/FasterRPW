#!/bin/bash
#SBATCH --job-name=rpw_extb
#SBATCH --partition=turin
#SBATCH --output=slurm_rpw_extb_%j.out
#SBATCH --error=slurm_rpw_extb_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:30:00

# ==============================================================================
# FILE: experiments/jobs/arc_7_external.sbatch
# PURPOSE:
#   NCSU ARC Slurm runner for experiments/exp_external_baselines.py.
#   Submit ONLY from $HOME: cd ~/FasterRPWExpanded && sbatch experiments/jobs/arc_7_external.sbatch
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_external_baselines.py
#
# REFERENCED BY:
#   - experiments/jobs/submit_all_arc.sh
#   - CONTRIBUTING.md
#
# ENTRY POINT / MAIN API:
#   sbatch experiments/jobs/arc_7_external.sbatch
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
LOG_FILE="$OUT_BASE/logs/rpw_extb_${SLURM_JOB_ID:-$STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host=$(hostname) JobID=${SLURM_JOB_ID:-interactive} Out=$OUT_BASE START exp_external_baselines.py" | tee -a "$LOG_FILE"
python -u "experiments/exp_external_baselines.py" --suite outliers highp --heap="$JVM_HEAP" 2>&1 | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE exp_external_baselines.py" | tee -a "$LOG_FILE"