"""
test_and_audit.py
Comprehensive correctness verification, 32-bit overflow protection, and black-box
JAR profiling for FasterRPW-main (RPW.py + optimaltransport.jar).

Place this file in FasterRPW-main/ and run:
    python test_and_audit.py
"""

import time
import math
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
from jpype import JArray, JDouble

# Import existing repo modules (starts JVM via RPW.py)
import RPW
import utils
from optimaltransport import Mapping


# ==============================================================================
# 1. EXACT ORACLE SOLVER (GROUND TRUTH FOR SMALL N)
# ==============================================================================

def exact_partial_wp(C_p, alpha, p):
    """
    Computes exact W_{p, alpha}(mu, nu) via linear programming (HiGHS)
    for uniform distributions of size n, given powered cost matrix C_p[i,j] = d(a_i, b_j)^p.
    """
    n = C_p.shape[0]
    if alpha <= 1e-12:
        return 0.0
    if alpha >= 1.0 - 1e-12:
        alpha = 1.0

    c_vec = C_p.ravel()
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
    return val ** (1.0 / p)


def exact_rpw_oracle(C_p, p, k=1.0, tol=1e-7):
    """
    Computes exact (p, k)-RPW distance w* = inf { eps in [0,1] | W_{p, 1-eps} <= k * eps }
    via bisection over eps in [0, 1].
    """
    w_full = exact_partial_wp(C_p, 1.0, p)
    if w_full <= 0.0:
        return 0.0

    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        w_mid = exact_partial_wp(C_p, 1.0 - mid, p)
        if w_mid <= k * mid:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ==============================================================================
# 2. INSTRUMENTED & BUG-FIXED RPW_ICML WRAPPER
# ==============================================================================

def rpw_icml_instrumented(
    n,
    X_array,
    Y_array,
    C_java,
    delta=0.05,
    k=1.0,
    p=2,
    use_icml_max_iters=False,
    reuse_java_matrix=True,
    raw_numpy_C=None,
    cap_huge_costs=False,
    verbose=True,
):
    """
    Bug-fixed & heavily instrumented version of RPW.RPW_ICML:
      - Prevents 32-bit int overflow in Java when g^p is tiny (p >= 4) by capping
        irrelevant huge costs (> 100 * g^p) before integer scaling by 1/s2.
      - Fixes infinite loop when APinfo.size == 0 (increments guess properly).
      - Fixes d_cost[0] <= 0 index wraparound (-1 -> interpolates from (0, 0)).
      - Fixes except-block guess step (+delta/4 instead of +delta).
      - Extracts hidden Java telemetry: getIterations(), getAPLengths(), getStopStep().
    """
    s1 = 2.0 * p * n / delta
    if use_icml_max_iters:
        max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))
    else:
        max_iters = int(((2.0 + 3.0 / (2.0 * p - 1.0)) * p) / (delta ** 2))

    min_val = 1.0
    guess = delta / 4.0

    stats = {
        "guesses_run": 0,
        "max_iters_cap": max_iters,
        "java_time_ms": 0.0,
        "marshaling_time_ms": 0.0,
        "postproc_time_ms": 0.0,
        "guess_logs": [],
    }

    while guess <= min_val + delta / 4.0:
        g_pow = math.pow(guess, p)
        s2 = (g_pow * delta) / (2.0 * p)
        if s2 <= 0.0:
            guess += delta / 4.0
            continue

        if verbose:
            print(f"    -> running p={p}, guess={guess:.4f} (s2={s2:.2e})...", end="\r", flush=True)

        t0 = time.perf_counter()
        if cap_huge_costs and raw_numpy_C is not None:
            # Any edge with cost > 100 * g^p can never be used at budget g^p.
            # Capping keeps scaled integer cost C_ij / s2 <= 200*p/delta (safe from 32-bit int overflow).
            cost_cap = max(100.0 * g_pow, 10.0 * s2)
            C_safe = np.minimum(raw_numpy_C, cost_cap)
            mat_arg = JArray(JArray(JDouble))(C_safe.tolist())
        elif reuse_java_matrix and C_java is not None:
            mat_arg = C_java
        else:
            mat_arg = np.array(raw_numpy_C.tolist())
        t_marshal = (time.perf_counter() - t0) * 1000.0
        stats["marshaling_time_ms"] += t_marshal

        t1 = time.perf_counter()
        gtSolver = Mapping(
            n, X_array, Y_array, mat_arg, delta, float(s1), float(s2), max_iters, True, p
        )
        raw_ap = gtSolver.getAPinfo()
        t_java_wall = (time.perf_counter() - t1) * 1000.0
        t_java_internal = float(gtSolver.getTimeTaken())
        java_iters = int(gtSolver.getIterations())
        java_ap_len = int(gtSolver.getAPLengths())
        java_stop = list(gtSolver.getStopStep())
        stats["java_time_ms"] += t_java_wall

        t2 = time.perf_counter()
        APinfo = np.array(raw_ap)
        num_ap_rows = 0 if APinfo.size == 0 else APinfo.shape[0]

        if APinfo.size == 0:
            stats["guesses_run"] += 1
            stats["guess_logs"].append(
                {
                    "guess": round(guess, 5),
                    "java_iters": java_iters,
                    "ap_rows": 0,
                    "ap_lengths": java_ap_len,
                    "stop_step": java_stop,
                    "final_flow": 0.0,
                    "final_cost_root": 0.0,
                    "java_wall_ms": round(t_java_wall, 2),
                }
            )
            stats["postproc_time_ms"] += (time.perf_counter() - t2) * 1000.0
            guess += delta / 4.0
            continue

        clean_mask = APinfo[:, 2] >= 1
        APinfo_cleaned = APinfo[clean_mask]
        if APinfo_cleaned.shape[0] == 0:
            stats["guesses_run"] += 1
            stats["postproc_time_ms"] += (time.perf_counter() - t2) * 1000.0
            guess += delta / 4.0
            continue

        betas = APinfo_cleaned[:, 2] / float(s1)
        cost_AP = APinfo_cleaned[:, 3] * float(s2) / float(s1)
        cumCost = np.cumsum(cost_AP)
        cumFlow = np.cumsum(betas)

        final_flow = float(cumFlow[-1])
        final_cost = float(cumCost[-1])
        final_cost_root = max(0.0, final_cost) ** (1.0 / p)
        estimate = (k * max(0.0, 1.0 - final_flow)) ** p

        if estimate > final_cost:
            cand = 1.0 - final_flow
            if min_val > cand:
                min_val = cand
        else:
            d_cost = (k * (1.0 - cumFlow)) ** p - cumCost
            cross_indices = np.nonzero(d_cost <= 0)[0]
            if cross_indices.size > 0:
                first_idx = int(cross_indices[0])
                if first_idx == 0:
                    x0, y0 = 0.0, 0.0
                    x1, y1 = float(cumFlow[0]), float(cumCost[0])
                else:
                    x0, y0 = float(cumFlow[first_idx - 1]), float(cumCost[first_idx - 1])
                    x1, y1 = float(cumFlow[first_idx]), float(cumCost[first_idx])

                alpha = RPW.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                res = 1.0 - alpha
                if min_val > res:
                    min_val = res

        stats["postproc_time_ms"] += (time.perf_counter() - t2) * 1000.0
        stats["guesses_run"] += 1
        stats["guess_logs"].append(
            {
                "guess": round(guess, 5),
                "java_iters": java_iters,
                "ap_rows": num_ap_rows,
                "ap_lengths": java_ap_len,
                "stop_step": java_stop,
                "final_flow": round(final_flow, 5),
                "final_cost_root": round(final_cost_root, 5),
                "java_wall_ms": round(t_java_wall, 2),
                "java_internal": round(t_java_internal, 2),
            }
        )
        guess += delta / 4.0

    if verbose:
        print(" " * 75, end="\r", flush=True)
    return min_val, stats


# ==============================================================================
# 3. DIAGNOSTIC SUITE
# ==============================================================================

def inspect_jar_api():
    print("=" * 78)
    print("STEP 1: INSPECTING optimaltransport.jar JAVA SIGNATURES")
    print("=" * 78)
    cls = Mapping.class_
    print(f"Loaded Java class: {cls.getName()}")
    print("Constructors:")
    for ctor in cls.getConstructors():
        print(f"  {ctor}")
    print("Public Methods:")
    for method in cls.getMethods():
        if str(method.getDeclaringClass().getName()).startswith("optimaltransport"):
            print(f"  {method}")
    print()


def test_correctness_against_exact_lp():
    print("=" * 78)
    print("STEP 2: EXACTNESS AUDIT AGAINST LINEAR PROGRAMMING ORACLE (n = 40)")
    print("=" * 78)
    rng = np.random.default_rng(42)
    n = 40
    X_arr = JArray(JDouble)([1.0 / n] * n)
    Y_arr = JArray(JDouble)([1.0 / n] * n)

    scenarios = {}

    # 1. Uniform unit square (normalized by sqrt(2))
    A1 = rng.uniform(0, 1, size=(n, 2))
    B1 = rng.uniform(0, 1, size=(n, 2))
    scenarios["Uniform_2D"] = cdist(A1, B1) / math.sqrt(2.0)

    # 2. Separated two-half square (ICML25 benchmark geometry)
    A2 = np.column_stack([rng.uniform(0, 0.5, n), rng.uniform(0, 1.0, n)])
    B2 = np.column_stack([rng.uniform(0.5, 1.0, n), rng.uniform(0, 1.0, n)])
    scenarios["HalfSpace_2D"] = cdist(A2, B2) / math.sqrt(2.0)

    # 3. 10% Adversarial Outlier Contamination (90% exact match, 10% at dist = 1.0)
    A3 = rng.uniform(0, 0.2, size=(n, 2))
    B3 = A3.copy()
    num_out = int(0.10 * n)
    B3[:num_out] += 0.7
    D3 = cdist(A3, B3)
    scenarios["Outlier_10pct"] = D3 / max(1.0, np.max(D3))

    # 4. Immediate Crossover Edge Case (all pairs far apart -> d_cost[0] <= 0)
    D4 = np.full((n, n), 0.95, dtype=np.float64)
    scenarios["AllFar_EdgeCase"] = D4

    delta = 0.05
    passed = 0
    total = 0

    for name, D in scenarios.items():
        for p in [2, 3, 4]:
            total += 1
            C_p = np.power(D, p)
            w_exact = exact_rpw_oracle(C_p, p=p, k=1.0)

            C_java = JArray(JArray(JDouble))(C_p.tolist())
            w_fixed, _ = rpw_icml_instrumented(
                n,
                X_arr,
                Y_arr,
                C_java,
                delta=delta,
                k=1.0,
                p=p,
                reuse_java_matrix=True,
                raw_numpy_C=C_p,
                cap_huge_costs=False,
                verbose=True,
            )

            if p <= 3:
                try:
                    w_orig, _ = RPW.RPW_ICML(
                        n, X_arr, Y_arr, np.array(C_p.tolist()), delta=delta, k=1.0, p=p
                    )
                except Exception:
                    w_orig = float("nan")
            else:
                w_orig = float("nan")

            err_fixed = abs(w_fixed - w_exact)
            err_orig = abs(w_orig - w_exact) if not math.isnan(w_orig) else float("nan")
            status = "PASS" if err_fixed <= delta + 1e-4 else "FAIL"
            if status == "PASS":
                passed += 1

            orig_str = f"{w_orig:.4f} (err={err_orig:.4f})" if not math.isnan(w_orig) else "skipped (p>=4)"
            print(
                f"[{status}] {name:<16} | p={p} | Exact={w_exact:.4f} | "
                f"Fixed={w_fixed:.4f} (err={err_fixed:.4f}) | Orig={orig_str}"
            )

    print(f"\nOracle Verification Summary: {passed}/{total} tests within delta={delta}.\n")


def audit_bottlenecks_and_jar_behavior():
    print("=" * 78)
    print("STEP 3: IMPLEMENTATION BOTTLENECK & JAR EARLY-TERMINATION AUDIT (n = 800)")
    print("=" * 78)
    rng = np.random.default_rng(123)
    n = 800
    d = 2
    p = 3
    delta = 0.08

    A = np.column_stack([rng.uniform(0, 0.5, n), rng.uniform(0, 1.0, n)])
    B = np.column_stack([rng.uniform(0.5, 1.0, n), rng.uniform(0, 1.0, n)])
    X_arr = JArray(JDouble)([1.0 / n] * n)
    Y_arr = JArray(JDouble)([1.0 / n] * n)

    # 3A. Compare distance computation: utils.py nested Python loops vs SciPy cdist
    t0 = time.perf_counter()
    C_orig = utils.compute_euclidean_distances(list(A), list(B), p)
    t_utils_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    C_vec = (cdist(A, B, metric="euclidean") / math.sqrt(d)) ** p
    t_vec_ms = (time.perf_counter() - t0) * 1000.0

    max_diff = float(np.max(np.abs(C_orig - C_vec)))
    print(f"1. Distance Matrix Build (n={n}, d={d}, p={p}):")
    print(f"   - utils.compute_euclidean_distances (Python loops): {t_utils_ms:8.2f} ms")
    print(f"   - Vectorized SciPy cdist:                           {t_vec_ms:8.2f} ms  ({t_utils_ms / max(t_vec_ms, 1e-6):.1f}x speedup)")
    print(f"   - Max numerical difference:                         {max_diff:.2e}\n")

    # 3B. Compare JPype per-guess marshaling vs single pre-allocated JDouble[][] reuse
    t0 = time.perf_counter()
    _, stats_copy = rpw_icml_instrumented(
        n,
        X_arr,
        Y_arr,
        None,
        delta=delta,
        k=1.0,
        p=p,
        reuse_java_matrix=False,
        raw_numpy_C=C_vec,
        cap_huge_costs=False,
        verbose=False,
    )
    t_copy_total = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_vec.tolist())
    t_preconvert = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    w_est, stats_reuse = rpw_icml_instrumented(
        n,
        X_arr,
        Y_arr,
        C_java,
        delta=delta,
        k=1.0,
        p=p,
        reuse_java_matrix=True,
        raw_numpy_C=C_vec,
        cap_huge_costs=False,
        verbose=False,
    )
    t_reuse_total = (time.perf_counter() - t0) * 1000.0

    print(f"2. JPype Marshaling & Solver Breakdown (n={n}, p={p}, delta={delta}):")
    print(
        f"   - Total time (re-marshaling matrix per guess): {t_copy_total:8.2f} ms "
        f"(Marshaling: {stats_copy['marshaling_time_ms']:.2f} ms, Java: {stats_copy['java_time_ms']:.2f} ms)"
    )
    print(
        f"   - Total time (capped/reused Java matrix):      {t_reuse_total + t_preconvert:8.2f} ms "
        f"(Marshaling: {stats_reuse['marshaling_time_ms'] + t_preconvert:.2f} ms, Java: {stats_reuse['java_time_ms']:.2f} ms)"
    )
    print(
        f"   - Estimated RPW w_hat = {w_est:.5f} | Guesses evaluated = {stats_reuse['guesses_run']} | "
        f"max_iters cap = {stats_reuse['max_iters_cap']}\n"
    )

    # 3C. Inspect per-guess behavior inside optimaltransport.jar
    print("3. Per-Guess Black-Box JAR Diagnostic (Java Iters, StopStep, and Runtime):")
    print(f"   {'Guess g':<10} | {'Java Iters':<10} | {'AP Rows':<9} | {'StopStep':<12} | {'Final Flow':<11} | {'Java (ms)':<10}")
    print("   " + "-" * 74)
    for row in stats_reuse["guess_logs"]:
        print(
            f"   {row['guess']:<10.5f} | {row['java_iters']:<10d} | {row['ap_rows']:<9d} | "
            f"{str(row.get('stop_step', '')):<12} | {row['final_flow']:<11.5f} | {row['java_wall_ms']:<10.2f}"
        )


if __name__ == "__main__":
    inspect_jar_api()
    test_correctness_against_exact_lp()
    audit_bottlenecks_and_jar_behavior()