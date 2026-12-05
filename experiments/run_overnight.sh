#!/usr/bin/env bash
# Overnight experiment queue:
#   Phase 1: Fast fail-fast canary checks (catch fatal bugs before bed)
#   Phase 2: Higher-risk / newer experiments (MNIST, Adversarial)
#   Phase 3: Proven long-running core sweeps (all suites)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/overnight_${STAMP}.log"
mkdir -p results/logs

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

run_step() {
    local name="$1"
    shift
    log "=== START: $name ==="
    log "CMD: $*"
    "$@" 2>&1 | tee -a "$LOG_FILE"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        log "!!! FAILED ($rc): $name !!!"
    else
        log "=== DONE (0): $name ==="
    fi
    return "$rc"
}

log "Overnight batch started | JVM_HEAP=$JVM_HEAP | Log=$LOG_FILE"

# ---------------------------------------------------------------------------
# PHASE 1: Fail-Fast Canary Checks (~1-2 mins - watch this before going to bed)
# ---------------------------------------------------------------------------
run_step "Canary 1: Package & JVM check" \
    python -u -c "import faster_rpw; faster_rpw.ensure_jvm(); print('JVM OK:', faster_rpw.get_jar_path())" || exit 1

run_step "Canary 2: Suite listing & imports" \
    python -u experiments/benchmark_icml_repro.py --list-suites || exit 1

log ">>> ALL CANARY CHECKS PASSED — STARTING EXPERIMENTS <<<"

# ---------------------------------------------------------------------------
# PHASE 2: Higher-Risk / Newer Suites First (isolated failures)
# ---------------------------------------------------------------------------
run_step "Exp: MNIST Benchmark Suite (SuiteE)" \
    python -u experiments/benchmark_icml_repro.py --suite mnist --heap="$JVM_HEAP"

run_step "Exp: Adversarial Benchmark Suite (SuiteD)" \
    python -u experiments/benchmark_icml_repro.py --suite adversarial --heap="$JVM_HEAP"

# ---------------------------------------------------------------------------
# PHASE 3: Remaining Core Reproduction Suites (Oracle, HalfSpace, Uniform)
# ---------------------------------------------------------------------------
run_step "Exp: Core ICML Suites (Oracle, HalfSpace, Uniform)" \
    python -u experiments/benchmark_icml_repro.py --suite oracle halfspace uniform --heap="$JVM_HEAP"

log "Overnight batch finished."
