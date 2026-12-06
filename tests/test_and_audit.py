"""
================================================================================
FILE: tests/test_and_audit.py
PURPOSE:
  Core correctness and audit test suite verifying RPW_Pruned and RPW_ICML against Exact_RPW_LP across edge cases, tolerances, and telemetry counters.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - None (top-level CLI / standalone entry point)

ENTRY POINT / MAIN API:
  Runnable via pytest -s tests/test_and_audit.py or python -u tests/test_and_audit.py.
================================================================================

NOTES / ORIGINAL DOCSTRING:
test_and_audit.py
Correctness verification against an exact HiGHS Linear Programming oracle
across p in {2, 4, 8, 9, 12, 16, 24, 32} for:
  - RPW_ICML   (pure RPW-fixed: long fast-path + automatic BigInteger fallback)
  - RPW_Pruned (archived infeasible-edge pruning variant)
  - RPW_LMR    (legacy single-shot baseline)

Run from repo root:
    python test_and_audit.py
"""

import os
import sys
import math
import time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
import jpype
from jpype import JArray, JDouble

# Ensure src/ is importable regardless of editable-install status
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import faster_rpw
from faster_rpw import RPW_ICML, RPW_Pruned, RPW_LMR

faster_rpw.ensure_jvm()
Mapping = jpype.JClass("optimaltransport.Mapping")


def exact_partial_wp(C_p, alpha, p):
    """Exact W_{p, alpha}(mu, nu) via HiGHS LP with bottleneck-cost rescaling for high p."""
    n = C_p.shape[0]
    if alpha <= 1e-12:
        return 0.0
    if alpha >= 1.0 - 1e-12:
        alpha = 1.0

    # Rescale by the alpha-quantile of row minimums so active optimal edges are O(1)
    # even at p = 32 (where d^32 ~ 1e-29 while max(C_p) ~ 1).
    row_mins = np.sort(np.min(C_p, axis=1))
    k_idx = min(n - 1, max(0, int(math.ceil(alpha * n)) - 1))
    scale = float(row_mins[k_idx])
    if scale <= 0.0:
        pos = C_p[C_p > 0]
        if pos.size == 0:
            return 0.0
        scale = float(np.min(pos))

    C_scaled = np.minimum(C_p / scale, 1e12)
    c_vec = C_scaled.ravel()
    A_ub = np.zeros((2 * n, n * n), dtype=np.float64)
    for i in range(n):
        A_ub[i, i * n:(i + 1) * n] = 1.0
    for j in range(n):
        A_ub[n + j, j::n] = 1.0
    b_ub = np.full(2 * n, 1.0 / n, dtype=np.float64)

    A_eq = np.ones((1, n * n), dtype=np.float64)
    b_eq = np.array([alpha], dtype=np.float64)

    res = linprog(
        c_vec,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed at alpha={alpha}: {res.message}")

    val = max(0.0, float(res.fun))
    return (val ** (1.0 / p)) * (scale ** (1.0 / p))


def exact_rpw_oracle(C_p, p, k=1.0, tol=1e-7):
    """Exact (p, k)-RPW distance w* = inf { eps in [0,1] | W_{p, 1-eps} <= k * eps }."""
    w_full = exact_partial_wp(C_p, 1.0, p)
    if w_full <= 0.0:
        return 0.0

    lo, hi = 0.0, 1.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        w_mid = exact_partial_wp(C_p, 1.0 - mid, p)
        if w_mid <= k * mid:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def inspect_jar_api():
    print("=" * 84)
    print("STEP 1: INSPECTING optimaltransport.jar JAVA SIGNATURES")
    print("=" * 84)
    cls = Mapping.class_
    print(f"Loaded JAR: {faster_rpw.get_jar_path()}")
    print(f"Java Class: {cls.getName()}")
    for ctor in cls.getConstructors():
        print(f"  {ctor}")
    print()


def test_high_p_accuracy_and_pruning_invariance():
    print("=" * 84)
    print("STEP 2: HIGH-P EXACT LP ORACLE AUDIT (p = 2..32, long -> BigInteger & Pruned)")
    print("=" * 84)
    rng = np.random.default_rng(42)
    n = 35
    X_arr = JArray(JDouble)([1.0 / n] * n)
    Y_arr = JArray(JDouble)([1.0 / n] * n)

    A_uni = rng.uniform(0, 1, size=(n, 2))
    B_uni = rng.uniform(0, 1, size=(n, 2))

    A_hs = np.column_stack([rng.uniform(0, 0.5, n), rng.uniform(0, 1.0, n)])
    B_hs = np.column_stack([rng.uniform(0.5, 1.0, n), rng.uniform(0, 1.0, n)])

    scenarios = {
        "Uniform_2D": cdist(A_uni, B_uni) / math.sqrt(2.0),
        "HalfSpace_2D": cdist(A_hs, B_hs) / math.sqrt(2.0),
    }

    delta = 0.10
    test_ps = [2, 4, 8, 9, 12, 16, 24, 32]
    passed = 0
    total = 0

    for name, D in scenarios.items():
        for p in test_ps:
            total += 1
            C_p = np.power(D, p)
            w_exact = exact_rpw_oracle(C_p, p=p, k=1.0)

            w_fixed, t_fixed = RPW_ICML(n, X_arr, Y_arr, C_p, delta=delta, k=1.0, p=p)
            w_pruned, t_pruned = RPW_Pruned(n, X_arr, Y_arr, C_p, delta=delta, k=1.0, p=p)

            try:
                w_lmr, _ = RPW_LMR(n, X_arr, Y_arr, C_p, delta=delta, k=1.0, p=p)
                lmr_str = f"{w_lmr:.4f}"
            except OverflowError:
                lmr_str = "OVF(64b)"

            err_fixed = abs(w_fixed - w_exact)
            err_pruned = abs(w_pruned - w_exact)
            invariance_diff = abs(w_fixed - w_pruned)

            ok = (err_fixed <= delta + 1e-4) and (err_pruned <= delta + 1e-4) and (invariance_diff <= (1.0 / n) + 1e-5)
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1

            print(
                f"[{status}] {name:<13} p={p:<2} | Exact={w_exact:.4f} | "
                f"Fixed={w_fixed:.4f} (err={err_fixed:.4f}) | "
                f"Pruned={w_pruned:.4f} (diff={invariance_diff:.1e}) | LMR={lmr_str}"
            )

    print(f"\nHigh-p Verification Summary: {passed}/{total} tests passed (all within delta={delta} & exact pruning invariance).\n")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    inspect_jar_api()
    test_high_p_accuracy_and_pruning_invariance()
