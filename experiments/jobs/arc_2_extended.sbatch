#!/bin/bash
#SBATCH --job-name=rpw_ext
#SBATCH --output=slurm_rpw_ext_%j.out
#SBATCH --error=slurm_rpw_ext_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:30:00

# NCSU ARC (arc.csc.ncsu.edu) Slurm compliance:
#   1. Submit from your home directory (sbatch fails if called from /mnt/beegfs):
#        cd ~/FasterRPWExpanded && sbatch experiments/jobs/arc_2_extended.sbatch
#   2. Large CSV outputs & logs are automatically stored in /mnt/beegfs/$USER/FasterRPWExpanded/results
#      to stay well below the 40GB home directory quota.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${SLURM_SUBMIT_DIR:-$REPO_ROOT}"

if [ -d "/mnt/beegfs" ] && [ -n "${USER:-}" ]; then
    OUT_BASE="/mnt/beegfs/$USER/FasterRPWExpanded/results"
    mkdir -p "$OUT_BASE/logs"
    if [ ! -e "results" ]; then
        ln -s "$OUT_BASE" results
    fi
else
    OUT_BASE="results"
    mkdir -p "$OUT_BASE/logs"
fi

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export JVM_HEAP="${JVM_HEAP:--Xmx24g}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="$OUT_BASE/logs/rpw_ext_${SLURM_JOB_ID:-$STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host=$(hostname) JobID=${SLURM_JOB_ID:-interactive} Out=$OUT_BASE START benchmark_extended_suites.py" | tee -a "$LOG_FILE"
python -u "experiments/benchmark_extended_suites.py" --suite all --heap=-Xmx24g 2>&1 | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE benchmark_extended_suites.py" | tee -a "$LOG_FILE"
