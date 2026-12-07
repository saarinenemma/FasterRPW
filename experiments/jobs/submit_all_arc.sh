#!/usr/bin/env bash
# Submit all 6 NCSU ARC Slurm jobs in parallel from $HOME (never from /mnt/beegfs).
set -euo pipefail

if [[ "$(pwd)" == /mnt/beegfs* ]]; then
    echo "ERROR: NCSU ARC forbids running sbatch from /mnt/beegfs. Run from your \$HOME repo directory." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

mkdir -p slurm_logs
for job in experiments/jobs/arc_*.sbatch; do
    echo "Submitting $job ..."
    sbatch "$job"
done

echo ""
echo "Current queue for $USER:"
squeue -u "$USER"
sbatch experiments/jobs/arc_7_external.sbatch
