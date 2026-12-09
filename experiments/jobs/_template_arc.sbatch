#!/bin/bash
#SBATCH --job-name=rpw_<tag>
#SBATCH --partition=turin
#SBATCH --output=slurm_rpw_<tag>_%j.out
#SBATCH --error=slurm_rpw_<tag>_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:30:00

# ==============================================================================
# FILE: experiments/jobs/_template_arc.sbatch
# PURPOSE:
#   Canonical NCSU ARC (arc.csc.ncsu.edu) Slurm batch runner template.
#   Routes results/logs/figures to /mnt/beegfs/$USER via symlink, omits --mem
#   for ARC RealMemory=1 compatibility, and enforces single-threaded BLAS.
#
# INTERNAL DEPENDENCIES:
#   - experiments/exp_<topic>.py
#
# REFERENCED BY:
#   - CONTRIBUTING.md
#   - experiments/jobs/submit_all_arc.sh
#
# ENTRY POINT / MAIN API:
#   cd ~/FasterRPWExpanded && sbatch experiments/jobs/_template_arc.sbatch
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
SCRIPT_NAME="exp_<topic>.py"
LOG_FILE="$OUT_BASE/logs/rpw_<tag>_${SLURM_JOB_ID:-$STAMP}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host=$(hostname) JobID=${SLURM_JOB_ID:-interactive} Out=$OUT_BASE START ${SCRIPT_NAME}" | tee -a "$LOG_FILE"
python -u "experiments/${SCRIPT_NAME}" --suite all --heap="$JVM_HEAP" 2>&1 | tee -a "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${SCRIPT_NAME}" | tee -a "$LOG_FILE"
# POST-CREATION CHECKLIST:
#   1. Update REFERENCED BY in experiments/exp_<topic>.py to include this runner.
#   2. Register arc_<num>_<topic>.sbatch in experiments/jobs/submit_all_arc.sh.
#   3. Register a quick smoke run in tests/test_experiments_smoke.py and run it.
#   4. Update web/portalContent.json with the experiment design and results.
