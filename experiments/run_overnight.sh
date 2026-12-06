#!/usr/bin/env bash
# Overnight experiment queue covering all 4 benchmark & scaling scripts:
#   Phase 1: Fast fail-fast canary checks (~1 min)
#   Phase 2: Core ICML 2025 reproduction suites (benchmark_icml_repro.py)
#   Phase 3: Extended geometry, adversarial, & MNIST suites (benchmark_extended_suites.py)
#   Phase 4: Exponent (p=1..32) scaling & BigInt limit suites (exp_p_scaling_limit.py)
#   Phase 5: Dimension (d=2..256) concentration, manifold, & noise suites (exp_dimension_scaling.py)
#   Phase 6: High-n (n=5,000..10,000, d=2, p in {1,2}) practical scale suite (Suite_LargeN_10K)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

export JVM_HEAP="${JVM_HEAP:--Xmx12g}"
STAMP="$(date +%Y-%m-%d-%H-%M)"
LOG_FILE="results/logs/overnight_${STAMP}.log"
mkdir -p results/logs

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" \vert{} tee -a "$LOG_FILE"
}

run_step() {
    local name="$1"
    shift
    log "=== START: $name ==="
    log "CMD: $*"
    "$@" 2>&1 \vert{} tee -a "$LOG_FILE"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        log "!!! FAILED ($rc):$name !!!"
    else
        log "=== DONE (0): $name ==="
    fi
    return "$rc"
}

log "Overnight batch started | JVM_HEAP=$JVM_HEAP \vert{} Log=$LOG_FILE"

# ---------------------------------------------------------------------------
# PHASE 1: Fail-Fast Canary Checks (~1 min)
# ---------------------------------------------------------------------------
run_step "Canary 1: Package & JVM check" \
    python -u -c "import faster_rpw; faster_rpw.ensure_jvm(); print('JVM OK:', faster_rpw.get_jar_path())" || exit 1

run_step "Canary 2: Suite registration across all 4 scripts" \
    bash -c "python experiments/benchmark_icml_repro.py --list-suites && \
             python experiments/benchmark_extended_suites.py --list-suites && \
             python experiments/exp_p_scaling_limit.py --list-suites && \
             python experiments/exp_dimension_scaling.py --list-suites" || exit 1

log ">>> ALL CANARY CHECKS PASSED — STARTING EXPERIMENTS <<<"

# ---------------------------------------------------------------------------
# PHASE 2: Core ICML 2025 Reproduction Suites
# ---------------------------------------------------------------------------
run_step "Exp 1/5: ICML Reproduction Suites (Oracle, Fig2-p, Fig3-d)" \
    python -u experiments/benchmark_icml_repro.py --suite all --heap="$JVM_HEAP"

# ---------------------------------------------------------------------------
# PHASE 3: Extended Geometries, Adversarial, & MNIST Suites
# ---------------------------------------------------------------------------
run_step "Exp 2/5: Extended Suites (Uniform2D, Normal2D, Adversarial, MNIST)" \
    python -u experiments/benchmark_extended_suites.py --suite uniform normal adversarial mnist --heap="$JVM_HEAP"

# ---------------------------------------------------------------------------
# PHASE 4: Exponent Scaling & BigInteger Limit Suites (p = 1..32)
# ---------------------------------------------------------------------------
run_step "Exp 3/5: Exponent Scaling Limit Suites (SuiteP1, SuiteP2, SuiteP3)" \
    python -u experiments/exp_p_scaling_limit.py --suite all --heap="$JVM_HEAP"

# ---------------------------------------------------------------------------
# PHASE 5: Ambient vs. Intrinsic Dimension & Noise Filtering Suites (d = 2..256)
# ---------------------------------------------------------------------------
run_step "Exp 4/5: Dimension Scaling Suites (SuiteD1, SuiteD2, SuiteD3)" \
    python -u experiments/exp_dimension_scaling.py --suite all --heap="$JVM_HEAP"

# ---------------------------------------------------------------------------
# PHASE 6: Practical Large-N Scaling Benchmark (n = 5,000..10,000, d=2, p in {1,2})
# ---------------------------------------------------------------------------
run_step "Exp 5/5: Large-N Practical Benchmark (Suite_LargeN_10K)" \
    python -u experiments/benchmark_extended_suites.py --suite largen --heap="$JVM_HEAP"

log "Overnight batch finished."
