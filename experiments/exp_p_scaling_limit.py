"""
================================================================================
FILE: experiments/exp_p_scaling_limit.py
PURPOSE:
  Exponent scaling and 64-bit overflow / BigInteger fallback benchmark (SuiteP1_HalfSpaceComparison, SuiteP1_UniformComparison, SuiteP2_UniformHighP, SuiteP2_HalfSpaceHighP, SuiteP3_FixedVsPruned) across p=1..32.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/plot_p_scaling_limit.py
  - experiments/run_overnight.sh
  - experiments/jobs/local_3_p_scaling.sh
  - experiments/jobs/arc_3_p_scaling.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --suite [p1|p1-uniform|p2|p2-halfspace|p3|all], --list-suites, --heap, --pub-dir, --pub-timeout, --fixed-timeout, --out.
================================================================================

NOTES / ORIGINAL DOCSTRING:
exp_p_scaling_limit.py
Modular p-scaling benchmark suites for (p, k)-RPW solvers:

1. SuiteP1_HalfSpaceComparison (aliases: comparison, halfspace, p1)
     4-way comparison (RPW_Pruned vs RPW_ICML_Fixed vs RPW_LMR vs RPW_ICML_PubRepo)
     on half_space across n in {500, 1000, 2000} and p = 2..10.

2. SuiteP1_UniformComparison (aliases: comparison-uniform, uniform-p1, p1-uniform)
     Equivalent 4-way comparison on uniform [0,1]^2 across n in {500, 1000, 2000} and p = 2..10.

3. SuiteP2_UniformHighP (aliases: highp, uniform, p2)
     Stress-tests RPW_ICML_Fixed (long -> BigInteger) and RPW_Pruned up to p = 32
     with a 300s per-run timeout across n in {500, 1000, 2000} and 5 uniform samplings.

4. SuiteP2_HalfSpaceHighP (aliases: highp-halfspace, halfspace-p2, p2-halfspace)
     Equivalent high-p stress-test (p = 1..32, 300s timeout) across 5 half_space samplings.

5. SuiteP3_FixedVsPruned (aliases: pruned, fixed-vs-pruned, p3)
     Head-to-head comparison of RPW_ICML_Fixed vs RPW_Pruned across p = 2..32
     measuring wallclock speedup, BigInteger fallback usage, and % pruned edges.

Usage:
  python -u experiments/exp_p_scaling_limit.py --list-suites
  python -u experiments/exp_p_scaling_limit.py --suite comparison --heap=-Xmx12g
  python -u experiments/exp_p_scaling_limit.py --suite pruned --heap=-Xmx12g
  python -u experiments/exp_p_scaling_limit.py --suite highp --heap=-Xmx12g
"""

import os
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
import sys
import csv
import json
import math
import time
import ctypes
import argparse
import tempfile
import threading
import subprocess
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist

import jpype
import jpype.imports
from jpype import JArray, JDouble


PUB_TAG = "v1.0-icml2025-pub"
PUB_COMMIT_SHA = "aa7947f"
INT64_SAFE_MAX = 9.0e15

SUITES = {
    "SuiteP1_HalfSpaceComparison": {
        "aliases": ["comparison", "halfspace", "p1"],
        "description": "4-way comparison (RPW_Pruned vs RPW_ICML_Fixed vs RPW_LMR vs PubRepo) on half_space, p=2..10",
        "dataset": "half_space",
        "n_values": [500, 1000, 2000],
        "p_values": list(range(2, 11)),
        "delta": 0.10,
        "d": 2,
        "trials": 2,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed", "RPW_ICML_PubRepo", "RPW_LMR"],
    },
    "SuiteP1_UniformComparison": {
        "aliases": ["comparison-uniform", "uniform-p1", "p1-uniform"],
        "description": "4-way comparison (RPW_Pruned vs RPW_ICML_Fixed vs RPW_LMR vs PubRepo) on uniform [0,1]^2, p=2..10",
        "dataset": "uniform",
        "n_values": [500, 1000, 2000],
        "p_values": list(range(2, 11)),
        "delta": 0.10,
        "d": 2,
        "trials": 2,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed", "RPW_ICML_PubRepo", "RPW_LMR"],
    },
    "SuiteP2_UniformHighP": {
        "aliases": ["highp", "uniform", "p2"],
        "description": "High-p ceiling (p=1..32, 300s timeout) for RPW_Pruned & RPW_ICML_Fixed on 5 uniform [0,1]^2 samplings",
        "dataset": "uniform",
        "n_values": [500, 1000, 2000],
        "p_values": list(range(1, 33)),
        "delta": 0.10,
        "d": 2,
        "trials": 5,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
    "SuiteP2_HalfSpaceHighP": {
        "aliases": ["highp-halfspace", "halfspace-p2", "p2-halfspace"],
        "description": "High-p ceiling (p=1..32, 300s timeout) for RPW_Pruned & RPW_ICML_Fixed on 5 half_space samplings",
        "dataset": "half_space",
        "n_values": [500, 1000, 2000],
        "p_values": list(range(1, 33)),
        "delta": 0.10,
        "d": 2,
        "trials": 5,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
    "SuiteP3_FixedVsPruned": {
        "aliases": ["pruned", "fixed-vs-pruned", "p3"],
        "description": "Head-to-head RPW_ICML_Fixed vs RPW_Pruned across p=2..32 (speedup, BigInt usage, % pruned edges)",
        "dataset": "uniform",
        "n_values": [500, 1000, 2000],
        "p_values": [2, 4, 6, 8, 9, 10, 12, 16, 20, 24, 28, 32],
        "delta": 0.10,
        "d": 2,
        "trials": 3,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
}


def resolve_suite_names(requested):
    return _resolve_suites(SUITES, requested)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Modular p-scaling limit suites for (p, k)-RPW solvers."
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=None,
        help="Suite name(s) or aliases to run (e.g., comparison, pruned, highp, all). Default: comparison.",
    )
    parser.add_argument(
        "--list-suites",
        action="store_true",
        help="List available p-scaling suites and exit.",
    )
    parser.add_argument(
        "--heap",
        default=os.environ.get("JVM_HEAP", "-Xmx12g"),
        help="JVM max heap size flag (default: $JVM_HEAP or -Xmx12g).",
    )
    parser.add_argument(
        "--pub-dir",
        default=os.environ.get("PUB_DIR", "../FasterRPW-pub"),
        help="Path to untouched publication snapshot worktree (default: ../FasterRPW-pub).",
    )
    parser.add_argument(
        "--pub-timeout",
        type=float,
        default=float(os.environ.get("PUB_TIMEOUT", "45.0")),
        help="Per-trial timeout in seconds for RPW_ICML_PubRepo (default: 45.0).",
    )
    parser.add_argument(
        "--fixed-timeout",
        type=float,
        default=float(os.environ.get("FIXED_TIMEOUT", "300.0")),
        help="Per-run timeout in seconds for RPW_ICML_Fixed and RPW_Pruned (default: 300.0 = 5 min).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Custom output CSV path (default: auto-timestamped file in results/).",
    )
    return parser.parse_args()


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


    if sys.platform == "win32":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def get_jvm_used_mb(java_runtime_cls):
    rt = java_runtime_cls.getRuntime()
    rt.gc()
    return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)


def generate_half_space(n, d=2, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    return A, B


def generate_uniform(n, d=2, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    A = rng.uniform(0.0, 1.0, size=(n, d))
    B = rng.uniform(0.0, 1.0, size=(n, d))
    return A, B


def generate_dataset(dataset_name, n, d=2, rng=None):
    if dataset_name == "half_space":
        return generate_half_space(n, d=d, rng=rng)
    if dataset_name == "uniform":
        return generate_uniform(n, d=d, rng=rng)
    raise ValueError(f"Unknown dataset '{dataset_name}'")


def compute_cost_matrix(A, B, p):
    d = A.shape[1]
    D = cdist(A, B, metric="euclidean") / math.sqrt(d)
    return np.power(D, p)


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
):
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    k_pow_p = float(k) ** int(p)
    C_norm = (C_np / k_pow_p) if k != 1.0 else C_np
    C_java = JArray(JArray(JDouble))(C_norm.tolist())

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
                max_iters, True, p, float(max_allowed), True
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
        "guesses": guesses,
        "bigint_guesses": bigint_guesses,
        "pruned_pct": pruned_pct,
        "gt_iters": total_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, peak_jvm_delta),
        "rss_mb": get_python_rss_mb(),
    }


def run_fixed_icml(
    n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0, timeout_s=300.0
):
    return _run_icml_variant(
        "RPW_ICML_Fixed", False, n, X_arr, Y_arr, C_np, delta, p,
        MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s
    )


def run_pruned_icml(
    n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0, timeout_s=300.0
):
    return _run_icml_variant(
        "RPW_Pruned", True, n, X_arr, Y_arr, C_np, delta, p,
        MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s
    )


def run_lmr_baseline(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    new_delta = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / new_delta
    s1 = alphaa * n

    C_java = JArray(JArray(JDouble))(C_np.tolist())
    gtSolver = None
    APinfo = None
    try:
        if (max_c * alphaa) > INT64_SAFE_MAX or s1 > INT64_SAFE_MAX:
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
        elif "INT64_SCALE_LIM" in str(e):
            status = "INT64_SCALE_LIM"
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

jar_abs = os.path.abspath("./optimaltransport.jar")
_orig_start = jpype.startJVM
def _safe_start(*a, **kw):
    if not jpype.isJVMStarted():
        res = _orig_start("-Xmx12g", classpath=[jar_abs])
        sys.modules["optimaltransport"] = jpype.JPackage("optimaltransport")
        return res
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


def run_suite(suite_name, args, MappingCls, JavaRuntimeCls, RPWMod):
    cfg = SUITES[suite_name]
    dataset_name = cfg["dataset"]
    n_values = cfg["n_values"]
    p_values = cfg["p_values"]
    delta = cfg["delta"]
    d = cfg["d"]
    trials = cfg["trials"]
    solvers = cfg["solvers"]

    if "RPW_ICML_PubRepo" in solvers:
        args.pub_dir = ensure_pub_snapshot(args.pub_dir)

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    csv_path = args.out or f"results/exp_p_scaling_limit_{suite_name}_{ts}.csv"

    fieldnames = [
        "suite", "dataset", "n", "d", "p", "delta", "trial",
        "method", "status", "w_hat", "wall_s", "java_s",
        "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    lmr_broken_n = set()
    pub_broken = False
    stopped_n_trial_method = set()

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"=== Running {suite_name} ===")
        print(
            f"Dataset={dataset_name} | n={n_values} | p={p_values[0]}..{p_values[-1]} | "
            f"delta={delta} | trials={trials} | fixed_timeout={args.fixed_timeout}s"
        )
        print(f"Writing results to: {csv_path}\n")
        header = (
            f"{'n':>5} {'p':>2} {'tr':>2} | {'Method':<18} | {'Status':<18} | "
            f"{'w_hat':>7} | {'Wall(s)':>8} {'Java(s)':>8} {'Prune%':>6} {'BigInt':>6} {'JVM(MB)':>8}"
        )
        print(header)
        print("-" * len(header))

        for n in n_values:
            trial_point_clouds = {}
            for trial in range(trials):
                rng = np.random.default_rng(5000 * trial + 31 * n + (7 if dataset_name == "uniform" else 0))
                trial_point_clouds[trial] = generate_dataset(dataset_name, n, d=d, rng=rng)

            for trial in range(trials):
                A, B = trial_point_clouds[trial]
                X_arr = JArray(JDouble)([1.0 / n] * n)
                Y_arr = JArray(JDouble)([1.0 / n] * n)
                prev_w_by_method = {}

                for p in p_values:
                    active_solvers = [
                        m for m in solvers
                        if (n, trial, m) not in stopped_n_trial_method
                        and not (m == "RPW_LMR" and n in lmr_broken_n)
                        and not (m == "RPW_ICML_PubRepo" and pub_broken)
                    ]
                    if not active_solvers:
                        break

                    C_np = compute_cost_matrix(A, B, p)
                    results = []
                    pruned_ref_w = None

                    if "RPW_Pruned" in solvers:
                        if (n, trial, "RPW_Pruned") in stopped_n_trial_method:
                            res_pruned = {
                                "method": "RPW_Pruned",
                                "status": "SKIP(PREV_STOP)",
                                "w_hat": float("nan"),
                                "wall_s": 0.0,
                                "java_s": float("nan"),
                                "guesses": -1,
                                "bigint_guesses": 0,
                                "pruned_pct": 0.0,
                                "gt_iters": -1,
                                "ap_len": -1,
                                "jvm_mb": float("nan"),
                                "rss_mb": 0.0,
                            }
                        else:
                            res_pruned = run_pruned_icml(
                                n, X_arr, Y_arr, C_np, delta=delta, p=p,
                                MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod,
                                timeout_s=args.fixed_timeout,
                            )
                            res_pruned = verify_run_invariants(
                                res_pruned, n, delta, prev_w_hat=prev_w_by_method.get("RPW_Pruned")
                            )
                            if res_pruned["status"] == "OK":
                                prev_w_by_method["RPW_Pruned"] = res_pruned["w_hat"]
                                pruned_ref_w = res_pruned["w_hat"]
                            else:
                                stopped_n_trial_method.add((n, trial, "RPW_Pruned"))
                        results.append(res_pruned)

                    if "RPW_ICML_Fixed" in solvers:
                        if (n, trial, "RPW_ICML_Fixed") in stopped_n_trial_method:
                            res_fixed = {
                                "method": "RPW_ICML_Fixed",
                                "status": "SKIP(PREV_STOP)",
                                "w_hat": float("nan"),
                                "wall_s": 0.0,
                                "java_s": float("nan"),
                                "guesses": -1,
                                "bigint_guesses": 0,
                                "pruned_pct": 0.0,
                                "gt_iters": -1,
                                "ap_len": -1,
                                "jvm_mb": float("nan"),
                                "rss_mb": 0.0,
                            }
                        else:
                            res_fixed = run_fixed_icml(
                                n, X_arr, Y_arr, C_np, delta=delta, p=p,
                                MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod,
                                timeout_s=args.fixed_timeout,
                            )
                            res_fixed = verify_run_invariants(
                                res_fixed,
                                n,
                                delta,
                                prev_w_hat=prev_w_by_method.get("RPW_ICML_Fixed"),
                                ref_w_hat=pruned_ref_w,
                            )
                            if res_fixed["status"] == "OK":
                                prev_w_by_method["RPW_ICML_Fixed"] = res_fixed["w_hat"]
                            else:
                                stopped_n_trial_method.add((n, trial, "RPW_ICML_Fixed"))
                        results.append(res_fixed)

                    if "RPW_ICML_PubRepo" in solvers:
                        if pub_broken:
                            res_pub = {
                                "method": "RPW_ICML_PubRepo",
                                "status": "SKIP(32b_OVF)",
                                "w_hat": float("nan"),
                                "wall_s": 0.0,
                                "java_s": float("nan"),
                                "guesses": -1,
                                "bigint_guesses": 0,
                                "pruned_pct": 0.0,
                                "gt_iters": -1,
                                "ap_len": -1,
                                "jvm_mb": float("nan"),
                                "rss_mb": 0.0,
                            }
                        else:
                            res_pub = run_pub_subprocess(
                                n, C_np, delta=delta, p=p,
                                pub_repo_dir=args.pub_dir, timeout_s=args.pub_timeout
                            )
                            res_pub = verify_run_invariants(
                                res_pub,
                                n,
                                delta,
                                prev_w_hat=prev_w_by_method.get("RPW_ICML_PubRepo"),
                                ref_w_hat=pruned_ref_w,
                            )
                            if res_pub["status"] == "OK":
                                prev_w_by_method["RPW_ICML_PubRepo"] = res_pub["w_hat"]
                            else:
                                pub_broken = True
                        results.append(res_pub)

                    if "RPW_LMR" in solvers:
                        if n in lmr_broken_n:
                            res_lmr = {
                                "method": "RPW_LMR",
                                "status": "SKIP(PREV_FAIL)",
                                "w_hat": float("nan"),
                                "wall_s": 0.0,
                                "java_s": float("nan"),
                                "guesses": -1,
                                "bigint_guesses": 0,
                                "pruned_pct": 0.0,
                                "gt_iters": -1,
                                "ap_len": -1,
                                "jvm_mb": float("nan"),
                                "rss_mb": 0.0,
                            }
                        else:
                            res_lmr = run_lmr_baseline(
                                n, X_arr, Y_arr, C_np, delta=delta, p=p,
                                MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod
                            )
                            res_lmr = verify_run_invariants(
                                res_lmr,
                                n,
                                delta,
                                prev_w_hat=prev_w_by_method.get("RPW_LMR"),
                                ref_w_hat=pruned_ref_w,
                            )
                            if res_lmr["status"] == "OK":
                                prev_w_by_method["RPW_LMR"] = res_lmr["w_hat"]
                            else:
                                lmr_broken_n.add(n)
                        results.append(res_lmr)

                    for r in results:
                        row = {
                            "suite": suite_name,
                            "dataset": dataset_name,
                            "n": n,
                            "d": d,
                            "p": p,
                            "delta": delta,
                            "trial": trial,
                            "method": r["method"],
                            "status": r["status"],
                            "w_hat": round(r["w_hat"], 6) if not math.isnan(r["w_hat"]) else "nan",
                            "wall_s": round(r["wall_s"], 4),
                            "java_s": round(r["java_s"], 4) if not math.isnan(r["java_s"]) else "nan",
                            "guesses": r["guesses"],
                            "bigint_guesses": r["bigint_guesses"],
                            "pruned_pct": round(r["pruned_pct"], 2),
                            "gt_iters": r["gt_iters"],
                            "ap_len": r["ap_len"],
                            "jvm_mb": round(r["jvm_mb"], 2) if not math.isnan(r["jvm_mb"]) else "nan",
                            "rss_mb": round(r["rss_mb"], 2),
                        }
                        writer.writerow(row)
                        f.flush()

                        w_str = f"{r['w_hat']:.4f}" if not math.isnan(r["w_hat"]) else "  nan  "
                        j_str = f"{r['java_s']:>8.3f}" if not math.isnan(r["java_s"]) else "     nan"
                        m_str = f"{r['jvm_mb']:>8.1f}" if not math.isnan(r["jvm_mb"]) else "     nan"
                        bi_str = f"{r['bigint_guesses']}/{r['guesses']}" if r["guesses"] > 0 else "-"
                        print(
                            f"{n:>5} {p:>2} {trial:>2} | {r['method']:<18} | {r['status']:<18} | "
                            f"{w_str:>7} | {r['wall_s']:>8.3f} {j_str} {r['pruned_pct']:>5.1f}% {bi_str:>6} {m_str}"
                        )
        print()


def main():
    args = parse_args()
    if args.list_suites:
        print("Available p-scaling suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg["aliases"])
            print(f"  - {canonical:<28} | aliases: {aliases}")
            print(f"      {cfg['description']}")
        return

    suite_names = resolve_suite_names(args.suite)

    import faster_rpw
    from faster_rpw import solver as RPWMod

    faster_rpw.ensure_jvm(args.heap)

    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    for suite_name in suite_names:
        run_suite(suite_name, args, MappingCls, JavaRuntimeCls, RPWMod)


if __name__ == "__main__":
    main()
