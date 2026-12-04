"""
benchmark_icml_repro.py
Reproduces the ICML 2025 Appendix C experiments and compares:
  1. RPW_ICML_Fixed   : Patched 64-bit JAR + exact ICML 2025 Python wrapper
  2. RPW_ICML_PubRepo : Untouched May 29, 2025 publication snapshot in ../FasterRPW-pub
                        (executed in an isolated subprocess to prevent JVM class collisions)
  3. RPW_LMR          : Raghvendra et al. (2024) LMR-based RPW baseline
  4. Approx_FixedAlpha_PW : Approximate fixed-alpha partial p-Wasserstein at alpha = 1 - w_hat
  5. Exact_RPW_LP     : Exact (p, k)-RPW oracle via HiGHS linear programming (for n <= 200)

Logs:
  - Returned RPW estimate w_hat and exactness error |w_hat - w*|
  - Total wall-clock time, distance matrix time, JPype marshaling time, and internal Java time
  - Outer guesses evaluated, total Gabow-Tarjan phases (iterations), total AP lengths
  - Python peak RSS (MB) and JVM heap memory delta (MB)
  - Saves detailed CSV in results/benchmark_icml_repro_*.csv
"""

import os
import sys
import csv
import json
import math
import time
import resource
import subprocess
from datetime import datetime

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import truncnorm
from scipy.optimize import linprog

import jpype
import jpype.imports
from jpype import JArray, JDouble

# Ensure patched 64-bit JAR is loaded in the main process
if not jpype.isJVMStarted():
    jpype.startJVM("-Xmx4g", classpath=["./optimaltransport.jar"])

from optimaltransport import Mapping
from java.lang import Runtime as JavaRuntime
import RPW


# ==============================================================================
# 1. MEMORY & TELEMETRY HELPERS
# ==============================================================================

def get_python_rss_mb():
    """Current max RSS in MB on Linux/macOS."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def get_jvm_used_mb():
    """Current JVM used heap memory in MB."""
    rt = JavaRuntime.getRuntime()
    rt.gc()
    used = rt.totalMemory() - rt.freeMemory()
    return used / (1024.0 * 1024.0)


# ==============================================================================
# 2. DATA GENERATORS (MATCHING ICML 2025 runner.py)
# ==============================================================================

def generate_dataset(n, d, mode="half_space", rng=None):
    """
    Reproduces runner.py point distributions:
      - 'half_space'  : A in [0, 0.5] x [0, 1]^(d-1), B in [0.5, 1.0] x [0, 1]^(d-1) (Appendix C)
      - 'uniform'     : A, B uniform in [0, 1]^d (Section 5 Uniform)
      - 'normal'      : A, B truncated normal in [0, 1]^d, mean=0.5, std=0.4 (Section 5 Normal)
      - 'normal_diff' : A truncated normal (mean=0.4, std=0.2), B truncated normal (mean=0.6, std=0.2)
    """
    if rng is None:
        rng = np.random.default_rng()

    if mode == "half_space":
        A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
        B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    elif mode == "normal":
        a_l, a_u = (0.0 - 0.5) / 0.4, (1.0 - 0.5) / 0.4
        A = truncnorm.rvs(a_l, a_u, loc=0.5, scale=0.4, size=(n, d), random_state=rng)
        B = truncnorm.rvs(a_l, a_u, loc=0.5, scale=0.4, size=(n, d), random_state=rng)
    elif mode == "normal_diff":
        a1, b1 = (0.0 - 0.4) / 0.2, (1.0 - 0.4) / 0.2
        a2, b2 = (0.0 - 0.6) / 0.2, (1.0 - 0.6) / 0.2
        A = truncnorm.rvs(a1, b1, loc=0.4, scale=0.2, size=(n, d), random_state=rng)
        B = truncnorm.rvs(a2, b2, loc=0.6, scale=0.2, size=(n, d), random_state=rng)
    else:  # 'uniform'
        A = rng.uniform(0.0, 1.0, size=(n, d))
        B = rng.uniform(0.0, 1.0, size=(n, d))

    return A, B


def compute_cost_matrix_fast(A, B, p):
    """Exact match to utils.compute_euclidean_distances(A, B, p): (||a - b||_2 / sqrt(d))^p."""
    d = A.shape[1]
    D = cdist(A, B, metric="euclidean") / math.sqrt(d)
    return np.power(D, p)


# ==============================================================================
# 3. SOLVER WRAPPERS WITH FULL INSTRUMENTATION
# ==============================================================================

def run_fixed_icml(n, X_arr, Y_arr, C_np, delta, p, k=1.0):
    """Instrumented Fixed ICML 2025 solver (64-bit JAR + exact Section 4.2 parameters)."""
    rss_before = get_python_rss_mb()
    jvm_before = get_jvm_used_mb()
    t_total_0 = time.perf_counter()

    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_ms = (time.perf_counter() - t_m0) * 1000.0

    s1 = (2.0 * p * n) / delta
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    min_val = 1.0
    guess = delta / 4.0
    java_internal_s = 0.0
    total_gt_iters = 0
    total_ap_len = 0
    guesses_run = 0

    while guess <= min_val + delta / 4.0:
        g = math.pow(guess, p)
        s2 = (g * delta) / (2.0 * p)
        if s2 <= 0.0:
            guess += delta / 4.0
            continue

        gtSolver = Mapping(n, X_arr, Y_arr, C_java, delta, float(s1), float(s2), max_iters, True, p)
        APinfo = np.array(gtSolver.getAPinfo())
        java_internal_s += float(gtSolver.getTimeTaken())
        total_gt_iters += int(gtSolver.getIterations())
        total_ap_len += int(gtSolver.getAPLengths())
        guesses_run += 1

        if APinfo.size == 0:
            guess += delta / 4.0
            continue

        clean_mask = APinfo[:, 2] >= 1
        APinfo_cleaned = APinfo[clean_mask]
        if APinfo_cleaned.shape[0] == 0:
            guess += delta / 4.0
            continue

        betas = APinfo_cleaned[:, 2] / float(s1)
        cost_AP = APinfo_cleaned[:, 3] * float(s2) / float(s1)
        cumCost = np.cumsum(cost_AP)
        cumFlow = np.cumsum(betas)

        estimate = (k * max(0.0, 1.0 - cumFlow[-1])) ** p
        if estimate > cumCost[-1]:
            cand = 1.0 - float(cumFlow[-1])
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

        guess += delta / 4.0

    wall_s = time.perf_counter() - t_total_0
    jvm_after = get_jvm_used_mb()
    rss_after = get_python_rss_mb()

    return {
        "method": "RPW_ICML_Fixed",
        "status": "OK",
        "w_hat": float(min_val),
        "wall_s": wall_s,
        "java_s": java_internal_s,
        "marshal_s": marshal_ms / 1000.0,
        "guesses": guesses_run,
        "gt_iters": total_gt_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, jvm_after - jvm_before),
        "rss_mb": rss_after,
    }


def run_lmr_baseline(n, X_arr, Y_arr, C_np, delta, p, k=1.0):
    """Instrumented Raghvendra et al. (2024) RPW_LMR baseline."""
    jvm_before = get_jvm_used_mb()
    t0 = time.perf_counter()

    new_delta = math.pow(delta / 2.0, p)
    alphaa = 4.0 * float(np.max(C_np)) / new_delta
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_s = time.perf_counter() - t_m0

    gtSolver = Mapping(n, X_arr, Y_arr, C_java, new_delta, float(s1), float(1.0 / alphaa), n ** 2, False, p)
    APinfo = np.array(gtSolver.getAPinfo())
    java_s = float(gtSolver.getTimeTaken())
    gt_iters = int(gtSolver.getIterations())
    ap_len = int(gtSolver.getAPLengths())

    w_hat = 0.0
    if APinfo.size > 0:
        clean_mask = APinfo[:, 2] >= 1
        APinfo_cleaned = APinfo[clean_mask]
        if APinfo_cleaned.shape[0] > 0:
            betas = APinfo_cleaned[:, 2] / float(s1)
            cost_AP = APinfo_cleaned[:, 3] / float(alphaa) / float(s1)
            cumCost = np.cumsum(cost_AP)
            cumFlow = np.cumsum(betas)
            totalFlow = cumFlow[-1]
            flowProgress = cumFlow / (1.0 * totalFlow)
            d_cost = (k * (1.0 - flowProgress)) ** p - cumCost
            cross_indices = np.nonzero(d_cost <= 0)[0]
            if cross_indices.size > 0:
                first_idx = int(cross_indices[0])
                if first_idx == 0:
                    x0, y0 = 0.0, 0.0
                    x1, y1 = float(flowProgress[0]), float(cumCost[0])
                else:
                    x0, y0 = float(flowProgress[first_idx - 1]), float(cumCost[first_idx - 1])
                    x1, y1 = float(flowProgress[first_idx]), float(cumCost[first_idx])
                alpha = RPW.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                w_hat = float(1.0 - alpha)

    wall_s = time.perf_counter() - t0
    jvm_after = get_jvm_used_mb()
    rss_after = get_python_rss_mb()

    return {
        "method": "RPW_LMR",
        "status": "OK",
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": 1,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": max(0.0, jvm_after - jvm_before),
        "rss_mb": rss_after,
    }


def run_approx_fixed_alpha_pw(n, X_arr, Y_arr, C_np, target_alpha, delta, p):
    """
    Approximate fixed-alpha partial p-Wasserstein W_{p, alpha} using the GT scaling solver
    at fixed mass fraction alpha = 1 - w_hat.
    """
    jvm_before = get_jvm_used_mb()
    t0 = time.perf_counter()

    eps = math.pow(delta / 2.0, p)
    alphaa = 4.0 * float(np.max(C_np)) / eps
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_s = time.perf_counter() - t_m0

    gtSolver = Mapping(n, X_arr, Y_arr, C_java, eps, float(s1), float(1.0 / alphaa), n ** 2, False, p)
    APinfo = np.array(gtSolver.getAPinfo())
    java_s = float(gtSolver.getTimeTaken())
    gt_iters = int(gtSolver.getIterations())
    ap_len = int(gtSolver.getAPLengths())

    wp_partial = 0.0
    if APinfo.size > 0:
        clean_mask = APinfo[:, 2] >= 1
        APinfo_cleaned = APinfo[clean_mask]
        betas = APinfo_cleaned[:, 2] / float(s1)
        cost_AP = APinfo_cleaned[:, 3] / float(alphaa) / float(s1)
        cumFlow = np.cumsum(betas)
        cumCost = np.cumsum(cost_AP)
        idx = int(np.searchsorted(cumFlow, target_alpha))
        idx = min(idx, len(cumCost) - 1)
        wp_partial = float(max(0.0, cumCost[idx]) ** (1.0 / p))

    wall_s = time.perf_counter() - t0
    jvm_after = get_jvm_used_mb()

    return {
        "method": "Approx_FixedAlpha_PW",
        "status": "OK",
        "w_hat": wp_partial,
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": 1,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": max(0.0, jvm_after - jvm_before),
        "rss_mb": get_python_rss_mb(),
    }


def run_pub_subprocess(n, C_np, delta, p, k=1.0, pub_repo_dir="../FasterRPW-pub", timeout_s=120.0):
    """
    Executes the untouched May 29, 2025 publication snapshot in ../FasterRPW-pub
    inside an isolated child process (zero JVM class-loading collisions).
    """
    if not os.path.isdir(pub_repo_dir):
        return {
            "method": "RPW_ICML_PubRepo",
            "status": "MISSING_DIR",
            "w_hat": float("nan"),
            "wall_s": 0.0,
            "java_s": float("nan"),
            "marshal_s": float("nan"),
            "guesses": -1,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": float("nan"),
            "rss_mb": 0.0,
        }

    tmp_npy = f"/tmp/rpw_pub_C_{os.getpid()}.npy"
    np.save(tmp_npy, C_np)

    worker_code = f"""
import os, sys, json, time, resource
import numpy as np

os.chdir({pub_repo_dir!r})
sys.path.insert(0, os.getcwd())

import jpype
from jpype import JArray, JDouble
import RPW
from java.lang import Runtime as JavaRuntime

rt = JavaRuntime.getRuntime()
rt.gc()
jvm_before = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

C = np.load({tmp_npy!r})
n = {n}
X_array = JArray(JDouble)([1.0 / n] * n)
Y_array = JArray(JDouble)([1.0 / n] * n)

t0 = time.perf_counter()
status = "OK"
w_hat, java_time = float("nan"), float("nan")
try:
    res = RPW.RPW_ICML(n, X_array, Y_array, np.array(C.tolist()), delta={delta}, k={k}, p={p})
    w_hat, java_time = float(res[0]), float(res[1])
except Exception as e:
    status = f"ERR:{{type(e).__name__}}"

wall_s = time.perf_counter() - t0
rt.gc()
jvm_after = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

print(json.dumps({{
    "method": "RPW_ICML_PubRepo",
    "status": status,
    "w_hat": w_hat,
    "wall_s": wall_s,
    "java_s": java_time,
    "marshal_s": float("nan"),
    "guesses": -1,
    "gt_iters": -1,
    "ap_len": -1,
    "jvm_mb": max(0.0, jvm_after - jvm_before),
    "rss_mb": rss_mb,
}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return {
                "method": "RPW_ICML_PubRepo",
                "status": f"CRASH(rc={proc.returncode})",
                "w_hat": float("nan"),
                "wall_s": timeout_s,
                "java_s": float("nan"),
                "marshal_s": float("nan"),
                "guesses": -1,
                "gt_iters": -1,
                "ap_len": -1,
                "jvm_mb": 0.0,
                "rss_mb": 0.0,
            }
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        return json.loads(lines[-1])
    except subprocess.TimeoutExpired:
        return {
            "method": "RPW_ICML_PubRepo",
            "status": f"TIMEOUT(>{timeout_s}s)",
            "w_hat": float("nan"),
            "wall_s": timeout_s,
            "java_s": float("nan"),
            "marshal_s": float("nan"),
            "guesses": -1,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": 0.0,
            "rss_mb": 0.0,
        }
    finally:
        if os.path.exists(tmp_npy):
            os.remove(tmp_npy)


def run_exact_rpw_lp(C_np, p, k=1.0, tol=1e-6):
    """Exact (p, k)-RPW oracle via HiGHS linear programming (tractable for n <= 200)."""
    t0 = time.perf_counter()
    n = C_np.shape[0]
    c_vec = C_np.ravel()
    A_ub = np.zeros((2 * n, n * n), dtype=np.float64)
    for i in range(n):
        A_ub[i, i * n:(i + 1) * n] = 1.0
    for j in range(n):
        A_ub[n + j, j::n] = 1.0
    b_ub = np.full(2 * n, 1.0 / n, dtype=np.float64)
    A_eq = np.ones((1, n * n), dtype=np.float64)

    def partial_wp(alpha):
        if alpha <= 1e-12:
            return 0.0
        res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([alpha]), bounds=(0.0, None), method="highs")
        return max(0.0, float(res.fun)) ** (1.0 / p)

    lo, hi = 0.0, 1.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if partial_wp(1.0 - mid) <= k * mid:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    wall_s = time.perf_counter() - t0
    return {
        "method": "Exact_RPW_LP",
        "status": "OK",
        "w_hat": 0.5 * (lo + hi),
        "wall_s": wall_s,
        "java_s": 0.0,
        "marshal_s": 0.0,
        "guesses": 26,
        "gt_iters": 0,
        "ap_len": 0,
        "jvm_mb": 0.0,
        "rss_mb": get_python_rss_mb(),
    }


# ==============================================================================
# 4. EXPERIMENT SUITES (EXACTNESS + ICML APPENDIX C REPRODUCTION)
# ==============================================================================

def run_benchmark_suite():
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    csv_path = f"results/benchmark_icml_repro_{ts}.csv"

    fieldnames = [
        "suite", "dataset", "n", "d", "p", "delta", "trial",
        "method", "status", "w_hat", "exact_w", "abs_err",
        "wall_s", "java_s", "marshal_s", "cost_mat_s",
        "guesses", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    # Suite A: Exactness & Overhead Audit against HiGHS LP Oracle (n = 80, d = 2, p in {2, 3, 4})
    # Suite B: ICML 2025 Appendix C Figure 2 Sweep (HalfSpace 2D, delta=0.1, n in {1000, 2000}, p in {2, 3, 4})
    # Suite C: ICML 2025 Appendix C Figure 3 Sweep (HalfSpace 2D, n=1000, p=3, delta in {0.10, 0.08, 0.06, 0.04})
    experiments = [
        # (suite_name, dataset, n, d, p, delta, trials, run_exact, run_pub, run_lmr, run_fixed_alpha)
        ("SuiteA_ExactOracle", "half_space", 80, 2, 2, 0.05, 2, True, True, True, True),
        ("SuiteA_ExactOracle", "half_space", 80, 2, 3, 0.05, 2, True, True, True, True),
        ("SuiteA_ExactOracle", "half_space", 80, 2, 4, 0.05, 2, True, True, True, True),
        ("SuiteA_ExactOracle", "uniform",    80, 2, 4, 0.05, 2, True, True, True, True),

        ("SuiteB_AppendixC_Fig2", "half_space", 1000, 2, 2, 0.10, 3, False, True, True, True),
        ("SuiteB_AppendixC_Fig2", "half_space", 1000, 2, 3, 0.10, 3, False, True, True, True),
        ("SuiteB_AppendixC_Fig2", "half_space", 1000, 2, 4, 0.10, 3, False, True, True, True),
        ("SuiteB_AppendixC_Fig2", "half_space", 2000, 2, 2, 0.10, 2, False, True, True, True),
        ("SuiteB_AppendixC_Fig2", "half_space", 2000, 2, 3, 0.10, 2, False, True, True, True),
        ("SuiteB_AppendixC_Fig2", "half_space", 2000, 2, 4, 0.10, 2, False, True, True, True),

        ("SuiteC_AppendixC_Fig3", "half_space", 1000, 2, 3, 0.10, 2, False, True, True, False),
        ("SuiteC_AppendixC_Fig3", "half_space", 1000, 2, 3, 0.08, 2, False, True, True, False),
        ("SuiteC_AppendixC_Fig3", "half_space", 1000, 2, 3, 0.06, 2, False, True, True, False),
        ("SuiteC_AppendixC_Fig3", "half_space", 1000, 2, 3, 0.04, 2, False, True, True, False),
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"Writing detailed benchmark results to: {csv_path}\n")
        header = (
            f"{'Suite':<21} | {'n':>4} {'p':>1} {'del':>4} | {'Method':<20} | {'Status':<11} | "
            f"{'w_hat':>7} {'Err':>6} | {'Wall(s)':>7} {'Java(s)':>7} | {'Iters':>6} {'JVM(MB)':>7}"
        )
        print(header)
        print("-" * len(header))

        for suite, dataset, n, d, p, delta, trials, do_exact, do_pub, do_lmr, do_fa in experiments:
            for trial in range(trials):
                rng = np.random.default_rng(1000 * trial + n + 17 * p)
                A, B = generate_dataset(n, d, mode=dataset, rng=rng)
                X_arr = JArray(JDouble)([1.0 / n] * n)
                Y_arr = JArray(JDouble)([1.0 / n] * n)

                tc0 = time.perf_counter()
                C_np = compute_cost_matrix_fast(A, B, p)
                cost_mat_s = time.perf_counter() - tc0

                exact_w = float("nan")
                results = []

                if do_exact:
                    res_ex = run_exact_rpw_lp(C_np, p=p)
                    exact_w = res_ex["w_hat"]
                    results.append(res_ex)

                res_fixed = run_fixed_icml(n, X_arr, Y_arr, C_np, delta=delta, p=p)
                results.append(res_fixed)

                if do_pub:
                    res_pub = run_pub_subprocess(n, C_np, delta=delta, p=p, timeout_s=120.0)
                    results.append(res_pub)

                if do_lmr:
                    res_lmr = run_lmr_baseline(n, X_arr, Y_arr, C_np, delta=delta, p=p)
                    results.append(res_lmr)

                if do_fa:
                    target_alpha = max(0.05, 1.0 - res_fixed["w_hat"])
                    res_fa = run_approx_fixed_alpha_pw(n, X_arr, Y_arr, C_np, target_alpha, delta=delta, p=p)
                    results.append(res_fa)

                for r in results:
                    abs_err = abs(r["w_hat"] - exact_w) if not (math.isnan(exact_w) or math.isnan(r["w_hat"])) else float("nan")
                    row = {
                        "suite": suite,
                        "dataset": dataset,
                        "n": n,
                        "d": d,
                        "p": p,
                        "delta": delta,
                        "trial": trial,
                        "method": r["method"],
                        "status": r["status"],
                        "w_hat": round(r["w_hat"], 6) if not math.isnan(r["w_hat"]) else "nan",
                        "exact_w": round(exact_w, 6) if not math.isnan(exact_w) else "nan",
                        "abs_err": round(abs_err, 6) if not math.isnan(abs_err) else "nan",
                        "wall_s": round(r["wall_s"], 4),
                        "java_s": round(r["java_s"], 4) if not math.isnan(r["java_s"]) else "nan",
                        "marshal_s": round(r["marshal_s"], 4) if not math.isnan(r["marshal_s"]) else "nan",
                        "cost_mat_s": round(cost_mat_s, 4),
                        "guesses": r["guesses"],
                        "gt_iters": r["gt_iters"],
                        "ap_len": r["ap_len"],
                        "jvm_mb": round(r["jvm_mb"], 2),
                        "rss_mb": round(r["rss_mb"], 2),
                    }
                    writer.writerow(row)
                    f.flush()

                    err_str = f"{abs_err:.4f}" if not math.isnan(abs_err) else "  -   "
                    w_str = f"{r['w_hat']:.4f}" if not math.isnan(r["w_hat"]) else "  nan  "
                    print(
                        f"{suite:<21} | {n:>4} {p:>1} {delta:>4.2f} | {r['method']:<20} | {r['status']:<11} | "
                        f"{w_str:>7} {err_str:>6} | {r['wall_s']:>7.3f} {r['java_s']:>7.3f} | "
                        f"{r['gt_iters']:>6d} {r['jvm_mb']:>7.1f}"
                    )


if __name__ == "__main__":
    run_benchmark_suite()