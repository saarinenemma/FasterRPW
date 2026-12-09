"""
================================================================================
FILE: experiments/_solver_wrappers.py
PURPOSE:
  Shared solver wrappers, JVM memory profiling, published-snapshot subprocess
  runner, and run-invariant verification helpers used across benchmark suites.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- experiments/_exp_utils.py
- src/faster_rpw/solver.py
- src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
- experiments/benchmark_icml_repro.py
- experiments/exp_p_scaling_limit.py
- experiments/exp_dimension_scaling.py
- experiments/exp_external_baselines.py

- experiments/exp_bin_scaling.py

ENTRY POINT / MAIN API:
  get_jvm_used_mb(), _run_icml_variant(), run_fixed_icml(), run_pruned_icml(), run_bin_icml(),
  run_lmr_baseline(), ensure_pub_snapshot(), run_pub_subprocess(),
  verify_run_invariants().
================================================================================
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import jpype
from jpype import JArray, JDouble
import numpy as np

from experiments._exp_utils import get_python_rss_mb

PUB_TAG = "v1.0-icml2025-pub"
PUB_COMMIT_SHA = "aa7947f"
INT64_SAFE_MAX = 9.0e15


def get_jvm_used_mb(java_runtime_cls):
    rt = java_runtime_cls.getRuntime()
    rt.gc()
    return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)


def ensure_pub_snapshot(pub_repo_dir, tag=PUB_TAG, expected_sha=PUB_COMMIT_SHA):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    abs_pub_dir = os.path.abspath(pub_repo_dir)

    if not os.path.exists(abs_pub_dir):
        print(f"[PubRepo] '{pub_repo_dir}' not found. Auto-creating git worktree at {tag} ({expected_sha})...")
        subprocess.run(["git", "-C", repo_root, "fetch", "--tags", "--quiet"], check=False, capture_output=True)
        subprocess.run(["git", "-C", repo_root, "worktree", "prune"], check=False, capture_output=True)
        res = subprocess.run(
            ["git", "-C", repo_root, "worktree", "add", abs_pub_dir, tag],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to auto-create publication worktree at '{abs_pub_dir}' from tag '{tag}':\n{res.stderr.strip()}"
            )

    sha_proc = subprocess.run(
        ["git", "-C", abs_pub_dir, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    if sha_proc.returncode != 0:
        raise RuntimeError(
            f"'{abs_pub_dir}' is not a valid git repository/worktree. "
            f"Remove it and re-run to auto-create from '{tag}', or pass --pub-dir."
        )

    actual_sha = sha_proc.stdout.strip()
    if not actual_sha.startswith(expected_sha):
        raise RuntimeError(
            f"Publication baseline mismatch in '{abs_pub_dir}': found commit '{actual_sha}', "
            f"expected '{expected_sha}' ({tag}). Run: git -C \"{abs_pub_dir}\" checkout {tag}"
        )

    dirty_proc = subprocess.run(
        ["git", "-C", abs_pub_dir, "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    )
    if dirty_proc.stdout.strip():
        raise RuntimeError(
            f"Publication worktree '{abs_pub_dir}' has uncommitted modifications:\n{dirty_proc.stdout.strip()}"
        )

    print(f"[PubRepo] Verified immutable publication snapshot: {abs_pub_dir} @ {actual_sha} ({tag})")
    return abs_pub_dir


def _run_icml_variant(
    method_name,
    enable_pruning,
    n,
    X_arr,
    Y_arr,
    C_np,
    delta,
    p,
    MappingCls,
    JavaRuntimeCls,
    RPWMod,
    k=1.0,
    timeout_s=300.0,
    collect_telemetry=False,
):
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    k_pow_p = float(k) ** int(p)
    C_norm = (C_np / k_pow_p) if k != 1.0 else C_np
    t_m0 = time.perf_counter()
    C_java = RPWMod._to_java_2d_double(C_norm)
    marshal_s = time.perf_counter() - t_m0

    s1 = (2.0 * p * n) / delta
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))
    global_max_cost = (
        float(n) * math.pow((1.0 + delta / 4.0) / float(k), p)
        if enable_pruning
        else float("inf")
    )

    min_val = 1.0
    guess = delta / 4.0
    java_s = 0.0
    total_iters = 0
    total_ap_len = 0
    guesses = 0
    bigint_guesses = 0
    total_pruned_edges = 0
    total_candidate_edges = 0
    peak_jvm_delta = 0.0
    status = "OK"

    JavaThread = jpype.JClass("java.lang.Thread")
    worker_jthread = JavaThread.currentThread()
    timed_out_flag = threading.Event()

    def _on_timeout():
        timed_out_flag.set()
        try:
            worker_jthread.interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout_s, _on_timeout) if timeout_s and timeout_s > 0 else None
    if timer is not None:
        timer.daemon = True
        timer.start()

    try:
        while guess <= min_val + delta / 4.0:
            if timed_out_flag.is_set() or (timeout_s and (time.perf_counter() - t0) > timeout_s):
                status = f"TIMEOUT(>{int(timeout_s)}s)"
                min_val = float("nan")
                break

            g = math.pow(guess / float(k), p)
            s2 = (g * delta) / (2.0 * p)
            if s2 <= 0.0:
                status = "UNDERFLOW"
                min_val = float("nan")
                break

            max_allowed = min(global_max_cost, float(n) * g) if enable_pruning else float("inf")

            gtSolver = MappingCls(
                n, X_arr, Y_arr, C_java, delta, float(s1), float(s2),
                max_iters, True, p, float(max_allowed), False
            )
            java_s += float(gtSolver.getTimeTaken())
            total_iters += int(gtSolver.getIterations())
            total_ap_len += int(gtSolver.getAPLengths())
            guesses += 1
            if gtSolver.isUsedBigInt():
                bigint_guesses += 1
            total_pruned_edges += int(gtSolver.getPrunedCount())
            total_candidate_edges += n * n

            cumFlow, cumCost = RPWMod._extract_ap_curves(gtSolver, s1, s2, k_pow_p)

            rt = JavaRuntimeCls.getRuntime()
            curr_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            peak_jvm_delta = max(peak_jvm_delta, curr_mb - jvm_before)
            del gtSolver

            if timed_out_flag.is_set() or (timeout_s and (time.perf_counter() - t0) > timeout_s):
                status = f"TIMEOUT(>{int(timeout_s)}s)"
                min_val = float("nan")
                break

            if cumFlow is None:
                guess += delta / 4.0
                continue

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
                    alpha = RPWMod.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                    res = 1.0 - alpha
                    if min_val > res:
                        min_val = res

            guess += delta / 4.0

    except Exception as e:
        err_name = type(e).__name__
        if timed_out_flag.is_set() or (timeout_s and (time.perf_counter() - t0) >= timeout_s):
            status = f"TIMEOUT(>{int(timeout_s)}s)"
        elif "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name:
            status = "OOM"
        else:
            status = f"ERR:{err_name}"
        min_val = float("nan")
    finally:
        if timer is not None:
            timer.cancel()
        try:
            JavaThread.interrupted()
        except Exception:
            pass
        del C_java
        JavaRuntimeCls.getRuntime().gc()

    wall_s = time.perf_counter() - t0
    if status == "OK" and timeout_s and wall_s > timeout_s:
        status = f"TIMEOUT(>{int(timeout_s)}s)"
        min_val = float("nan")

    if status == "OK" and collect_telemetry and enable_pruning:
        try:
            C_java_tel = RPWMod._to_java_2d_double(C_norm)
            total_pruned_edges = 0
            total_candidate_edges = 0
            bigint_guesses = 0
            g_tel = delta / 4.0
            while g_tel <= min_val + delta / 4.0:
                gv = math.pow(g_tel / float(k), p)
                s2v = (gv * delta) / (2.0 * p)
                if s2v <= 0.0:
                    break
                ma = min(global_max_cost, float(n) * gv)
                st_sol = MappingCls(
                    n, X_arr, Y_arr, C_java_tel, delta, float(s1), float(s2v),
                    max_iters, True, p, float(ma), True
                )
                if st_sol.isUsedBigInt():
                    bigint_guesses += 1
                total_pruned_edges += int(st_sol.getPrunedCount())
                total_candidate_edges += n * n
                del st_sol
                g_tel += delta / 4.0
            del C_java_tel
        except Exception:
            pass

    pruned_pct = (
        100.0 * total_pruned_edges / total_candidate_edges
        if total_candidate_edges > 0
        else 0.0
    )

    return {
        "method": method_name,
        "status": status,
        "w_hat": float(min_val),
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": guesses,
        "bigint_guesses": bigint_guesses,
        "pruned_pct": pruned_pct,
        "gt_iters": total_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, peak_jvm_delta),
        "rss_mb": get_python_rss_mb(),
    }


def run_fixed_icml(
    n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod,
    k=1.0, timeout_s=300.0, collect_telemetry=False
):
    return _run_icml_variant(
        "RPW_ICML_Fixed", False, n, X_arr, Y_arr, C_np, delta, p,
        MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s,
        collect_telemetry=collect_telemetry
    )


def run_pruned_icml(
    n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod,
    k=1.0, timeout_s=300.0, collect_telemetry=False
):
    return _run_icml_variant(
        "RPW_Pruned", True, n, X_arr, Y_arr, C_np, delta, p,
        MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s,
        collect_telemetry=collect_telemetry
    )


def run_bin_icml(
    n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod,
    k=1.0, enable_pruning=True, timeout_s=300.0, collect_telemetry=False, method_name=None
):
    """Instrumented tube-trapping bisection solver (RPW_Bin) for benchmark suites."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    k_pow_p = float(k) ** int(p)
    C_norm = (C_np / k_pow_p) if k != 1.0 else C_np
    t_m0 = time.perf_counter()
    C_java = RPWMod._to_java_2d_double(C_norm)
    marshal_s = time.perf_counter() - t_m0

    delta_in = 0.5 * float(delta)
    s1 = (2.0 * p * n) / delta_in
    max_iters = int(math.ceil((8.0 * p) / (delta_in ** 2)))
    global_max_cost = (
        float(n) * math.pow((1.0 + delta_in / 4.0) / float(k), p)
        if enable_pruning
        else float("inf")
    )

    low, high, best_upper = 0.0, 1.0, 1.0
    java_s = 0.0
    total_iters = 0
    total_ap_len = 0
    guesses = 0
    bigint_guesses = 0
    total_pruned_edges = 0
    total_candidate_edges = 0
    peak_jvm_delta = 0.0
    status = "OK"

    JavaThread = jpype.JClass("java.lang.Thread")
    worker_jthread = JavaThread.currentThread()
    timed_out_flag = threading.Event()

    def _on_timeout():
        timed_out_flag.set()
        try:
            worker_jthread.interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout_s, _on_timeout) if timeout_s and timeout_s > 0 else None
    if timer is not None:
        timer.daemon = True
        timer.start()

    try:
        while (high - low) > 0.5 * float(delta):
            if timed_out_flag.is_set() or (timeout_s and (time.perf_counter() - t0) > timeout_s):
                status = f"TIMEOUT(>{int(timeout_s)}s)"
                best_upper = float("nan")
                break

            mid = 0.5 * (low + high)
            g_mid = math.pow(mid / float(k), p)
            s2 = (g_mid * delta_in) / (2.0 * p)
            if s2 <= 0.0:
                low = mid
                continue

            g_high = math.pow(high / float(k), p)
            max_allowed = min(global_max_cost, float(n) * g_high) if enable_pruning else float("inf")

            gtSolver = MappingCls(
                n, X_arr, Y_arr, C_java, delta_in, float(s1), float(s2),
                max_iters, True, p, float(max_allowed), False
            )
            java_s += float(gtSolver.getTimeTaken())
            total_iters += int(gtSolver.getIterations())
            total_ap_len += int(gtSolver.getAPLengths())
            guesses += 1
            if gtSolver.isUsedBigInt():
                bigint_guesses += 1
            total_pruned_edges += int(gtSolver.getPrunedCount())
            total_candidate_edges += n * n

            cand, _, _, feasible = RPWMod._eval_guess_curve(gtSolver, s1, s2, k_pow_p, p, k)

            rt = JavaRuntimeCls.getRuntime()
            curr_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            peak_jvm_delta = max(peak_jvm_delta, curr_mb - jvm_before)
            del gtSolver

            if not feasible or cand is None:
                low = mid
                continue

            best_upper = min(best_upper, max(mid, cand))
            if cand <= mid + 1e-12:
                high = mid
            else:
                low = mid

    except Exception as e:
        err_name = type(e).__name__
        if timed_out_flag.is_set() or (timeout_s and (time.perf_counter() - t0) >= timeout_s):
            status = f"TIMEOUT(>{int(timeout_s)}s)"
        elif "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name:
            status = "OOM"
        else:
            status = f"ERR:{err_name}"
        best_upper = float("nan")
    finally:
        if timer is not None:
            timer.cancel()
        try:
            JavaThread.interrupted()
        except Exception:
            pass
        del C_java
        JavaRuntimeCls.getRuntime().gc()

    wall_s = time.perf_counter() - t0
    w_hat = float(min(best_upper, high)) if status == "OK" else float("nan")

    if status == "OK" and collect_telemetry and enable_pruning:
        try:
            C_java_tel = RPWMod._to_java_2d_double(C_norm)
            total_pruned_edges = 0
            total_candidate_edges = 0
            bigint_guesses = 0
            lo_t, hi_t = 0.0, 1.0
            while (hi_t - lo_t) > 0.5 * float(delta):
                mid_t = 0.5 * (lo_t + hi_t)
                gm = math.pow(mid_t / float(k), p)
                s2t = (gm * delta_in) / (2.0 * p)
                if s2t <= 0.0:
                    lo_t = mid_t
                    continue
                gh = math.pow(hi_t / float(k), p)
                ma = min(global_max_cost, float(n) * gh)
                st_sol = MappingCls(
                    n, X_arr, Y_arr, C_java_tel, delta_in, float(s1), float(s2t),
                    max_iters, True, p, float(ma), True
                )
                if st_sol.isUsedBigInt():
                    bigint_guesses += 1
                total_pruned_edges += int(st_sol.getPrunedCount())
                total_candidate_edges += n * n
                cand_t, _, _, feas_t = RPWMod._eval_guess_curve(st_sol, s1, s2t, k_pow_p, p, k)
                del st_sol
                if not feas_t or cand_t is None:
                    lo_t = mid_t
                elif cand_t <= mid_t + 1e-12:
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            del C_java_tel
        except Exception:
            pass

    pruned_pct = (
        100.0 * total_pruned_edges / total_candidate_edges
        if total_candidate_edges > 0
        else 0.0
    )

    m_label = method_name or ("RPW_Bin" if enable_pruning else "RPW_Bin_Unpruned")
    return {
        "method": m_label,
        "status": status,
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": guesses,
        "bigint_guesses": bigint_guesses,
        "pruned_pct": pruned_pct,
        "gt_iters": total_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, peak_jvm_delta),
        "rss_mb": get_python_rss_mb(),
    }


def run_lmr_baseline(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    """Instrumented Raghvendra et al. (2024) RPW_LMR baseline from ICML 2025 Appendix C."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    new_delta = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / new_delta if max_c > 0.0 else 4.0 / new_delta
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = RPWMod._to_java_2d_double(C_np)
    marshal_s = time.perf_counter() - t_m0

    gtSolver = None
    APinfo = None
    try:
        if s1 > RPWMod.INT32_SAFE_MAX:
            raise OverflowError("INT32_SUPPLY_OVF")
        if max_c > 0.0 and (max_c * alphaa) > RPWMod.INT64_SAFE_MAX:
            raise OverflowError("INT64_SCALE_LIM")

        gtSolver = MappingCls(
            n, X_arr, Y_arr, C_java, new_delta, float(s1), float(1.0 / alphaa),
            n ** 2, False, p, float("inf"), False
        )
        APinfo = np.array(gtSolver.getAPinfo())
        java_s = float(gtSolver.getTimeTaken())
        gt_iters = int(gtSolver.getIterations())
        ap_len = int(gtSolver.getAPLengths())

        rt = JavaRuntimeCls.getRuntime()
        peak_jvm_delta = max(0.0, ((rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)) - jvm_before)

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
                    alpha = RPWMod.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                    w_hat = float(1.0 - alpha)

        status = "OK"
    except Exception as e:
        err_name = type(e).__name__
        if "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name:
            status = "OOM"
        elif "INT64_SCALE_LIM" in str(e) or "INT32_SUPPLY_OVF" in str(e):
            status = str(e)
        else:
            status = f"ERR:{err_name}"
        w_hat = float("nan")
        java_s = float("nan")
        gt_iters = 0
        ap_len = 0
        peak_jvm_delta = 0.0
    finally:
        if gtSolver is not None:
            del gtSolver
        if APinfo is not None:
            del APinfo
        del C_java
        JavaRuntimeCls.getRuntime().gc()

    wall_s = time.perf_counter() - t0
    return {
        "method": "RPW_LMR",
        "status": status,
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": 1,
        "bigint_guesses": 0,
        "pruned_pct": 0.0,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": peak_jvm_delta,
        "rss_mb": get_python_rss_mb(),
    }


def run_pub_subprocess(n, C_np, delta, p, k=1.0, pub_repo_dir="../FasterRPW-pub", timeout_s=120.0):
    """Executes untouched May 29, 2025 publication snapshot in ../FasterRPW-pub."""
    if not os.path.isdir(pub_repo_dir):
        return {
            "method": "RPW_ICML_PubRepo",
            "status": "MISSING_DIR",
            "w_hat": float("nan"),
            "wall_s": 0.0,
            "java_s": float("nan"),
            "marshal_s": float("nan"),
            "guesses": -1,
            "bigint_guesses": -1,
            "pruned_pct": 0.0,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": float("nan"),
            "rss_mb": 0.0,
        }

    tmp_npy = os.path.join(tempfile.gettempdir(), f"rpw_pub_C_{os.getpid()}.npy")
    np.save(tmp_npy, C_np)

    template = """
import os, sys, json, time, types
import numpy as np

os.chdir(__PUB_DIR__)
sys.path.insert(0, os.getcwd())

if "torch" not in sys.modules:
    try:
        import torch
    except ImportError:
        sys.modules["torch"] = types.ModuleType("torch")

import jpype
import jpype.imports

import glob

_orig_get_default_jvm = jpype.getDefaultJVMPath

def _find_jvm_fallback():
    try:
        return _orig_get_default_jvm()
    except Exception:
        pass
    java_home = os.environ.get("JAVA_HOME", "")
    candidates = []
    if java_home:
        candidates.append(os.path.join(java_home, "bin", "server", "jvm.dll"))
    for pattern in [
        "C:/Program Files/Java/*/bin/server/jvm.dll",
        "C:/Program Files/Eclipse Adoptium/*/bin/server/jvm.dll",
        "C:/Program Files/Microsoft/*/bin/server/jvm.dll",
        "C:/Program Files/Amazon Corretto/*/bin/server/jvm.dll",
        "C:/Program Files/Zulu/*/bin/server/jvm.dll",
    ]:
        candidates.extend(glob.glob(pattern))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None

jar_abs = os.path.abspath("./optimaltransport.jar")
_orig_start = jpype.startJVM
def _safe_start(*a, **kw):
    if not jpype.isJVMStarted():
        jvm_path = _find_jvm_fallback()
        if jvm_path:
            res = _orig_start(jvm_path, "-Xmx12g", classpath=[jar_abs])
        else:
            res = _orig_start("-Xmx12g", classpath=[jar_abs])
        sys.modules["optimaltransport"] = jpype.JPackage("optimaltransport")
        return res
jpype.getDefaultJVMPath = _find_jvm_fallback
jpype.startJVM = _safe_start

from jpype import JArray, JDouble
import RPW

_PubMapping = jpype.JClass("optimaltransport.Mapping")
_loaded_jar = str(_PubMapping.class_.getProtectionDomain().getCodeSource().getLocation().getPath())
assert "FasterRPW-pub" in _loaded_jar and "FasterRPWExpanded" not in _loaded_jar, f"Wrong JAR loaded: {_loaded_jar}"

from java.lang import Runtime as JavaRuntime

rt = JavaRuntime.getRuntime()
rt.gc()
jvm_before = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

C = np.load(__TMP_NPY__)
n = __N__
X_array = JArray(JDouble)([1.0 / n] * n)
Y_array = JArray(JDouble)([1.0 / n] * n)

t0 = time.perf_counter()
status = "OK"
w_hat, java_time = float("nan"), float("nan")
try:
    res = RPW.RPW_ICML(n, X_array, Y_array, np.array(C.tolist()), delta=__DELTA__, k=__K__, p=__P__)
    w_hat, java_time = float(res[0]), float(res[1])
except Exception as e:
    status = f"ERR:{type(e).__name__}"

wall_s = time.perf_counter() - t0
rt.gc()
jvm_after = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

print(json.dumps({
    "method": "RPW_ICML_PubRepo",
    "status": status,
    "w_hat": w_hat,
    "wall_s": wall_s,
    "java_s": java_time,
    "marshal_s": float("nan"),
    "guesses": -1,
    "bigint_guesses": -1,
    "pruned_pct": 0.0,
    "gt_iters": -1,
    "ap_len": -1,
    "jvm_mb": max(0.0, jvm_after - jvm_before),
    "rss_mb": 0.0,
}))
"""
    worker_code = (
        template
        .replace("__PUB_DIR__", repr(os.path.abspath(pub_repo_dir)))
        .replace("__TMP_NPY__", repr(tmp_npy))
        .replace("__N__", str(n))
        .replace("__DELTA__", repr(float(delta)))
        .replace("__K__", repr(float(k)))
        .replace("__P__", str(int(p)))
    )

    t_sub0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        sub_wall = time.perf_counter() - t_sub0
        if proc.returncode != 0:
            err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
            tail = err_lines[-1][:28] if err_lines else f"rc={proc.returncode}"
            return {
                "method": "RPW_ICML_PubRepo",
                "status": f"ERR:{tail}",
                "w_hat": float("nan"),
                "wall_s": sub_wall,
                "java_s": float("nan"),
                "marshal_s": float("nan"),
                "guesses": -1,
                "bigint_guesses": -1,
                "pruned_pct": 0.0,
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
            "status": f"TIMEOUT(>{int(timeout_s)}s)",
            "w_hat": float("nan"),
            "wall_s": timeout_s,
            "java_s": float("nan"),
            "marshal_s": float("nan"),
            "guesses": -1,
            "bigint_guesses": -1,
            "pruned_pct": 0.0,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": 0.0,
            "rss_mb": 0.0,
        }
    finally:
        if os.path.exists(tmp_npy):
            os.remove(tmp_npy)


def verify_run_invariants(r, n, delta, prev_w_hat=None, ref_w_hat=None):
    """
    Distinguishes genuine speedups from silent arithmetic failures using:
      1. Domain bounds: w_hat in [0, 1] and non-trivial execution.
      2. Jensen/L_p monotonicity: w*(p) is non-decreasing in p on a fixed point cloud.
      3. Cross-solver agreement against RPW_Pruned (pure long arithmetic): |w - w_pruned| <= delta + 1/n.
    """
    if r["status"] != "OK":
        return r
    w = r["w_hat"]
    if math.isnan(w) or w < -1e-6 or w > 1.0 + 1e-6:
        r["status"] = "SILENT_FAIL(BOUNDS)"
        return r
    if r["guesses"] == 0 or (w < 1.0 - delta and r["gt_iters"] == 0):
        r["status"] = "SILENT_FAIL(NO_WORK)"
        return r
    if prev_w_hat is not None and not math.isnan(prev_w_hat):
        if w < prev_w_hat - (2.0 * delta + 1e-4):
            r["status"] = "SILENT_FAIL(NON_MONOTONE)"
            return r
    if ref_w_hat is not None and not math.isnan(ref_w_hat) and r["method"] != "RPW_Pruned":
        if abs(w - ref_w_hat) > (delta + 1.0 / n + 1e-4):
            r["status"] = "SILENT_FAIL(REF_DRIFT)"
            return r
    return r
