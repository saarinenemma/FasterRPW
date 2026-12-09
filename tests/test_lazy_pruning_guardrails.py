"""
================================================================================
FILE: tests/test_lazy_pruning_guardrails.py
PURPOSE:
  Architectural regression and mathematical guardrail tests verifying:
  1. Lazy row expansion in GTTransport.java performs zero upfront O(n^2)
     pruning scans when collect_telemetry=False and matches collect_telemetry=True
     bit-for-bit.
  2. Discrete mass-quantum pruning (cutoff = s1 * (guess/k)^p, s1 = 2pn/delta)
     is strictly lossless on both uniform and highly skewed non-uniform weights.
  3. RPW_Pruned and RPW_Bin remain in 64-bit long registers (0 BigInteger
     guesses) at high cost exponents (p = 12, 16).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md

ENTRY POINT / MAIN API:
  run_all_tests() -> Runnable via pytest -s tests/test_lazy_pruning_guardrails.py
  or python -u tests/test_lazy_pruning_guardrails.py.
================================================================================
"""

import os
import sys
import math
import numpy as np
from scipy.spatial.distance import cdist
import jpype
from jpype import JArray, JDouble

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod


def _make_clustered_instance(n, d=2, seed=42, skew_weights=False):
    """Generate unit-diameter normalized distances and uniform or skewed weights."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.0, 1.0, size=(n, d))
    B = np.clip(A + rng.normal(0.0, 0.015, size=(n, d)), 0.0, 1.0)
    perm = rng.permutation(n)
    B = B[perm]

    if skew_weights:
        w_x = np.full(n, 0.30 / max(1, n - 2), dtype=np.float64)
        w_x[0] = 0.45
        w_x[1] = 0.25
        w_y = np.full(n, 0.30 / max(1, n - 2), dtype=np.float64)
        w_y[perm[0]] = 0.45
        w_y[perm[1]] = 0.25
    else:
        w_x = np.full(n, 1.0 / n, dtype=np.float64)
        w_y = np.full(n, 1.0 / n, dtype=np.float64)

    dist = cdist(A, B, metric="euclidean") / math.sqrt(d)
    X = JArray(JDouble)(w_x.tolist())
    Y = JArray(JDouble)(w_y.tolist())
    return X, Y, dist


def test_zero_upfront_scan_and_lazy_row_expansion(heap="-Xmx12g"):
    """Verify Mapping skips O(n^2) pruning scans when collectTelemetry=False and
    produces identical Gabow-Tarjan trajectories to collectTelemetry=True."""
    faster_rpw.ensure_jvm(heap)
    n, d, p, delta = 120, 2, 2, 0.05
    X, Y, dist = _make_clustered_instance(n, d=d, seed=101)
    C = np.power(dist, p)

    Mapping = jpype.JClass("optimaltransport.Mapping")
    s1 = (2.0 * p * n) / delta
    guess = 0.008
    g = math.pow(guess, p)
    s2 = (g * delta) / (2.0 * p)
    max_allowed = s1 * g
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    C_java = JArray(JArray(JDouble))(C.tolist())
    solver_fast = Mapping(
        n,
        X,
        Y,
        C_java,
        delta,
        float(s1),
        float(s2),
        max_iters,
        True,
        p,
        float(max_allowed),
        float(max_allowed),
        True,
        False,
        False,  # collectTelemetry=False
    )
    assert int(solver_fast.getPrunedCount()) == 0
    assert not bool(solver_fast.isUsedBigInt())

    solver_telem = Mapping(
        n,
        X,
        Y,
        C_java,
        delta,
        float(s1),
        float(s2),
        max_iters,
        True,
        p,
        float(max_allowed),
        float(max_allowed),
        True,
        False,
        True,  # collectTelemetry=True
    )
    assert int(solver_telem.getPrunedCount()) > 0
    assert int(solver_fast.getIterations()) == int(solver_telem.getIterations())
    np.testing.assert_array_equal(
        np.array(solver_fast.getAPinfo()),
        np.array(solver_telem.getAPinfo()),
    )


def test_lossless_pruning_uniform_and_skewed_weights(heap="-Xmx12g"):
    """RPW_Pruned (with and without telemetry) must match RPW_ICML within strict
    precision on both uniform and heavily skewed non-uniform weights."""
    faster_rpw.ensure_jvm(heap)
    n, d, p, delta = 45, 2, 2, 0.05

    for skew_weights in (False, True):
        for k in (0.5, 1.0):
            X, Y, dist = _make_clustered_instance(
                n, d=d, seed=7, skew_weights=skew_weights
            )
            C = np.power(dist, p)

            w_fixed, _ = RPWMod.RPW_ICML(n, X, Y, C=C, delta=delta, k=k, p=p)
            w_pruned_default, _ = RPWMod.RPW_Pruned(
                n, X, Y, C=C, delta=delta, k=k, p=p, collect_telemetry=False
            )
            telem_default = RPWMod.get_last_telemetry()
            assert telem_default["pruned_pct"] == 0.0

            w_pruned_telem, _ = RPWMod.RPW_Pruned(
                n, X, Y, C=C, delta=delta, k=k, p=p, collect_telemetry=True
            )
            telem_active = RPWMod.get_last_telemetry()
            assert telem_active["pruned_pct"] > 0.0

            assert abs(float(w_pruned_default) - float(w_pruned_telem)) <= 1e-14
            assert abs(float(w_pruned_default) - float(w_fixed)) <= 1e-12

            on_demand = RPWMod.get_pruning_telemetry(C, delta=delta, k=k, p=p)
            assert 0 <= on_demand["pruned_count"] <= n * n
            assert on_demand["total_edges"] == n * n


def test_high_p_zero_bigint_fallback(heap="-Xmx12g"):
    """At high p (p >= 9), RPW_Pruned must stay in 64-bit long registers
    (0 bigint_guesses) while matching RPW_ICML."""
    faster_rpw.ensure_jvm(heap)
    n, d, delta = 40, 2, 0.1

    for p in (12, 16):
        X, Y, dist = _make_clustered_instance(n, d=d, seed=21)
        C = np.power(dist, p)

        w_fixed, _ = RPWMod.RPW_ICML(n, X, Y, C=C, delta=delta, k=1.0, p=p)
        telem_fixed = RPWMod.get_last_telemetry()
        assert telem_fixed["bigint_guesses"] >= 1

        w_pruned, _ = RPWMod.RPW_Pruned(n, X, Y, C=C, delta=delta, k=1.0, p=p)
        telem_pruned = RPWMod.get_last_telemetry()
        assert telem_pruned["bigint_guesses"] == 0
        assert abs(float(w_pruned) - float(w_fixed)) <= 1e-12


def test_rpw_bin_accuracy_and_pruning_consistency(heap="-Xmx12g"):
    """RPW_Bin must match RPW_Pruned within additive tolerance delta on both
    uniform and skewed distributions."""
    faster_rpw.ensure_jvm(heap)
    n, d, p, delta = 50, 2, 2, 0.04

    for skew_weights in (False, True):
        X, Y, dist = _make_clustered_instance(
            n, d=d, seed=33, skew_weights=skew_weights
        )
        C = np.power(dist, p)
        w_ref, _ = RPWMod.RPW_Pruned(n, X, Y, C=C, delta=delta, k=1.0, p=p)
        w_bin, _ = RPWMod.RPW_Bin(
            n, X, Y, C=C, delta=delta, k=1.0, p=p, enable_pruning=True
        )
        assert 0.0 <= float(w_bin) <= 1.0
        assert abs(float(w_bin) - float(w_ref)) <= delta


def run_all_tests(heap="-Xmx12g"):
    test_zero_upfront_scan_and_lazy_row_expansion(heap=heap)
    test_lossless_pruning_uniform_and_skewed_weights(heap=heap)
    test_high_p_zero_bigint_fallback(heap=heap)
    test_rpw_bin_accuracy_and_pruning_consistency(heap=heap)


if __name__ == "__main__":
    run_all_tests()
    print("[PASS] test_lazy_pruning_guardrails")
