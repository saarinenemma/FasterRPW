#!/bin/bash
#SBATCH --job-name=rpw_pscl
#SBATCH --partition=turin
#SBATCH --output=slurm_rpw_pscl_%j.out
#SBATCH --error=slurm_rpw_pscl_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:30:00

# NCSU ARC (arc.csc.ncsu.edu) Slurm compliance:
#   Submit ONLY from $HOME (sbatch fails if invoked from /mnt/beegfs):
#     cd ~/FasterRPWExpanded && sbatch experiments/jobs/arc_3_p_scaling.sbatch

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
LOG_FILE="$OUT_BASE/logs/rpw_pscl_${SLURM_JOB_ID:-$STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host=$(hostname) JobID=${SLURM_JOB_ID:-interactive} Out=$OUT_BASE START exp_p_scaling_limit.py" | tee -a "$LOG_FILE"
python -u "experiments/exp_p_scaling_limit.py" --suite all --heap=-Xmx24g 2>&1 | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE exp_p_scaling_limit.py" | tee -a "$LOG_FILE"
