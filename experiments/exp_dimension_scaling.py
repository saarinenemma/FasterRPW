"""
================================================================================
FILE: experiments/exp_dimension_scaling.py
PURPOSE:
  Ambient vs. intrinsic dimension scaling and outlier robustness benchmark (SuiteD1_AmbientConcentration, SuiteD2_IntrinsicVsAmbient, SuiteD3_NoiseRobustness) across d=2..256.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/plot_dimension_scaling.py
  - experiments/run_overnight.sh
  - experiments/jobs/local_4_dim_scaling.sh
  - experiments/jobs/arc_4_dim_scaling.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --suite [ambient|intrinsic|noise|all], --list-suites, --heap, --timeout, --out.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/exp_dimension_scaling.py
Modular dimension-scaling benchmark suites for (p, k)-RPW solvers:

1. SuiteD1_AmbientConcentration (aliases: ambient, d1)
     Isolates silent ambient-dimension dependence on Uniform([0,1]^d) across
     d in {2, 4, 8, 16, 32, 64, 128, 256}, n in {500, 1000}, p in {2, 4}.
     Tracks distance concentration (dist_cv), empirical measure inflation (w_hat),
     edge-pruning collapse (pruned_pct), and solver wallclock.

2. SuiteD2_IntrinsicVsAmbient (aliases: intrinsic, manifold, d2)
     Contrasts isotropic Uniform([0,1]^d) against structured geometries at the
     exact same ambient d in {8, 16, 32, 64, 128, 256}:
       - uniform             : isotropic [0,1]^d
       - structured_fraction : 1/8 structured bimodal coordinates + 7/8 uniform
       - embedded_manifold   : 2D clustered manifold orthonormal-projected into R^d
       - digits_real         : real-world UCI/sklearn load_digits (d=64) vs uniform (d=64)

3. SuiteD3_NoiseRobustness (aliases: noise, robustness, d3)
     2x2 noise-filtering experiment across d in {2, 8, 32, 128}:
       - Geometries: uniform vs embedded_manifold
       - Corruptions: outlier_10pct (10% adversarial outliers) vs dense_static (N(0, 0.08^2 I_d) on all points)
     Compares RPW recovery error |w_noisy - w_clean| against non-robust full Wasserstein W_p.

Usage:
  python -u experiments/exp_dimension_scaling.py --list-suites
  python -u experiments/exp_dimension_scaling.py --suite ambient --heap=-Xmx12g
  python -u experiments/exp_dimension_scaling.py --suite intrinsic --heap=-Xmx12g
  python -u experiments/exp_dimension_scaling.py --suite noise --heap=-Xmx12g
  python -u experiments/exp_dimension_scaling.py --suite all --heap=-Xmx12g
"""

import os
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
import sys
import csv
import math
import time
import ctypes
import argparse
import threading
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

import jpype
from jpype import JArray, JDouble


INT64_SAFE_MAX = 9.0e15

SUITES = {
    "SuiteD1_AmbientConcentration": {
        "aliases": ["ambient", "d1"],
        "description": "Ambient d=2..256 on Uniform([0,1]^d) exposing measure convergence & pruning collapse",
        "n_values": [500, 1000],
        "d_values": [2, 4, 8, 16, 32, 64, 128, 256],
        "p_values": [2, 4],
        "delta": 0.10,
        "k": 1.0,
        "trials": 3,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed", "RPW_LMR"],
    },
    "SuiteD2_IntrinsicVsAmbient": {
        "aliases": ["intrinsic", "manifold", "d2"],
        "description": "Isotropic uniform vs structured-fraction, 2D embedded manifold (d=8..256), & load_digits (d=64)",
        "n_values": [500],
        "d_values": [8, 16, 32, 64, 128, 256],
        "p_values": [2],
        "delta": 0.10,
        "k": 1.0,
        "trials": 3,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
    "SuiteD3_NoiseRobustness": {
        "aliases": ["noise", "robustness", "d3"],
        "description": "2x2 noise-filtering audit (10% outliers vs dense static x uniform vs manifold, d=2..128)",
        "n_values": [400],
        "d_values": [2, 8, 32, 128],
        "p_values": [2],
        "delta": 0.08,
        "k": 0.65,
        "trials": 3,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
}


def resolve_suite_names(requested):
    return _resolve_suites(SUITES, requested)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Modular dimension-scaling suites for (p, k)-RPW solvers."
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=None,
        help="Suite name(s) or aliases to run (ambient, intrinsic, noise, all). Default: ambient.",
    )
    parser.add_argument(
        "--list-suites",
        action="store_true",
        help="List available dimension-scaling suites and exit.",
    )
    parser.add_argument(
        "--heap",
        default=os.environ.get("JVM_HEAP", "-Xmx12g"),
        help="JVM max heap size flag (default: $JVM_HEAP or -Xmx12g).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("SOLVER_TIMEOUT", "180.0")),
        help="Per-run timeout in seconds (default: 180.0).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Custom output CSV path (default: auto-timestamped file in results/).",
    )
    return parser.parse_args()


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


# ---------------------------------------------------------------------------
# Dataset Generators (Isotropic vs. Structured vs. Manifold vs. Real Digits)
# ---------------------------------------------------------------------------

def generate_uniform(n, d, rng):
    A = rng.uniform(0.0, 1.0, size=(n, d))
    B = rng.uniform(0.0, 1.0, size=(n, d))
    return A, B


def generate_structured_fraction(n, d, rng, struct_frac=0.25):
    """
    A constant fraction `struct_frac` of coordinates follow a correlated low-rank
    cluster structure (shared latent factor across all structured coordinates),
    while the remaining (1 - struct_frac) coordinates are low-amplitude uniform background.
    """
    d_struct = max(1, int(round(d * struct_frac)))
    d_noise = max(0, d - d_struct)

    def _sample_structured(m):
        z = rng.choice([0.1, 0.9], size=(m, 1))
        sig = np.clip(np.repeat(z, d_struct, axis=1) + rng.normal(0.0, 0.03, size=(m, d_struct)), 0.0, 1.0)
        if d_noise > 0:
            uni = rng.uniform(0.0, 0.35, size=(m, d_noise))
            return np.hstack([sig, uni])
        return sig

    return _sample_structured(n), _sample_structured(n)


def generate_embedded_manifold(n, d, rng, intrinsic_d=2):
    """
    Samples a low-dimensional clustered manifold in R^{intrinsic_d} and embeds it
    into ambient R^d via a Haar-random orthonormal projection Q (intrinsic_d x d),
    scaled so normalized Euclidean distances match the 2D intrinsic geometry.
    """
    k_eff = min(intrinsic_d, d)
    G = rng.normal(0.0, 1.0, size=(d, k_eff))
    Q, _ = np.linalg.qr(G)
    Q = Q[:, :k_eff].T  # shape (k_eff, d), rows orthonormal

    def _sample_latent(m):
        c_idx = rng.integers(0, 4, size=m)
        base_centers = np.array([
            [0.2, 0.2],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.8, 0.8],
        ])
        if k_eff > 2:
            extra = rng.uniform(0.2, 0.8, size=(4, k_eff - 2))
            base_centers = np.hstack([base_centers, extra])
        else:
            base_centers = base_centers[:, :k_eff]
        Z = base_centers[c_idx] + rng.normal(0.0, 0.035, size=(m, k_eff))
        # Scale by sqrt(d / k_eff) so ||X_i - X_j||_2 / sqrt(d) == ||Z_i - Z_j||_2 / sqrt(k_eff)
        return (Z @ Q) * math.sqrt(d / float(k_eff))

    return _sample_latent(n), _sample_latent(n)


def generate_digits_dataset(rng, max_per_class=175):
    """
    Loads real-world handwritten digits (d = 64, pixel intensities in [0, 1]) comparing
    digit '0' vs digit '1'. Uses scikit-learn load_digits if installed, otherwise
    loads/caches MNIST from Google Cloud Storage (storage.googleapis.com/cvdf-datasets/mnist)
    and 4x4 block-pools 28x28 -> 8x8 (d = 64) with zero extra dependencies.
    """
    try:
        from sklearn.datasets import load_digits
        digits = load_digits()
        X_all = digits.data / 16.0
        y_all = digits.target
    except ImportError:
        import gzip
        import struct
        import urllib.request
        os.makedirs("data", exist_ok=True)
        img_gz = os.path.join("data", "t10k-images-idx3-ubyte.gz")
        lbl_gz = os.path.join("data", "t10k-labels-idx1-ubyte.gz")
        base_url = "https://storage.googleapis.com/cvdf-datasets/mnist"
        if not os.path.exists(img_gz):
            urllib.request.urlretrieve(f"{base_url}/t10k-images-idx3-ubyte.gz", img_gz)
        if not os.path.exists(lbl_gz):
            urllib.request.urlretrieve(f"{base_url}/t10k-labels-idx1-ubyte.gz", lbl_gz)
        with gzip.open(img_gz, "rb") as f:
            _, num, rows, cols = struct.unpack(">IIII", f.read(16))
            imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols).astype(np.float64) / 255.0
        with gzip.open(lbl_gz, "rb") as f:
            _, num = struct.unpack(">II", f.read(8))
            y_all = np.frombuffer(f.read(), dtype=np.uint8)
        # Pad 28x28 -> 32x32 and 4x4 average-pool -> 8x8 (d = 64)
        padded = np.pad(imgs, ((0, 0), (2, 2), (2, 2)), mode="constant")
        X_all = padded.reshape(num, 8, 4, 8, 4).mean(axis=(2, 4)).reshape(num, 64)

    X0 = X_all[y_all == 0]
    X1 = X_all[y_all == 1]
    n_act = min(max_per_class, len(X0), len(X1))
    idx0 = rng.choice(len(X0), size=n_act, replace=False)
    idx1 = rng.choice(len(X1), size=n_act, replace=False)
    return n_act, X0[idx0], X1[idx1]


def compute_distance_and_cost(A, B, p):
    d = A.shape[1]
    D = cdist(A, B, metric="euclidean") / math.sqrt(d)
    dist_mean = float(np.mean(D))
    dist_std = float(np.std(D))
    dist_cv = (dist_std / dist_mean) if dist_mean > 0.0 else 0.0
    return D, np.power(D, p), dist_mean, dist_cv


def exact_full_wasserstein(C_np, p):
    """Exact full-transport W_p(mu, nu) (eps = 0) via Jonker-Volgenant matching."""
    n = C_np.shape[0]
    r_ind, c_ind = linear_sum_assignment(C_np)
    mean_cost = float(np.sum(C_np[r_ind, c_ind])) / float(n)
    return math.pow(max(0.0, mean_cost), 1.0 / float(p))


# ---------------------------------------------------------------------------
# Solver Runners
# ---------------------------------------------------------------------------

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
    timeout_s=180.0,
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


def verify_run_invariants(r, n, delta, ref_w_hat=None):
    if r["status"] != "OK":
        return r
    w = r["w_hat"]
    if math.isnan(w) or w < -1e-6 or w > 1.0 + 1e-6:
        r["status"] = "SILENT_FAIL(BOUNDS)"
        return r
    if r["guesses"] == 0 or (w < 1.0 - delta and r["gt_iters"] == 0):
        r["status"] = "SILENT_FAIL(NO_WORK)"
        return r
    if ref_w_hat is not None and not math.isnan(ref_w_hat) and r["method"] != "RPW_Pruned":
        if abs(w - ref_w_hat) > (delta + 1.0 / n + 1e-4):
            r["status"] = "SILENT_FAIL(REF_DRIFT)"
            return r
    return r


# ---------------------------------------------------------------------------
# Suite Execution Engines
# ---------------------------------------------------------------------------

def _write_row(writer, f, suite_name, geometry, noise_type, n, d, p, delta, k, trial,
               dist_mean, dist_cv, clean_w, full_wp, r):
    rec_err = abs(r["w_hat"] - clean_w) if (not math.isnan(clean_w) and not math.isnan(r["w_hat"])) else float("nan")
    row = {
        "suite": suite_name,
        "geometry": geometry,
        "noise_type": noise_type,
        "n": n,
        "d": d,
        "p": p,
        "delta": delta,
        "k": k,
        "trial": trial,
        "dist_mean": round(dist_mean, 6),
        "dist_cv": round(dist_cv, 6),
        "clean_w_hat": round(clean_w, 6) if not math.isnan(clean_w) else "nan",
        "full_wp": round(full_wp, 6) if not math.isnan(full_wp) else "nan",
        "recovery_err": round(rec_err, 6) if not math.isnan(rec_err) else "nan",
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
    print(
        f"{geometry:<19} {noise_type:<13} {n:>4} {d:>4} p={p} tr={trial} | "
        f"{r['method']:<15} | {r['status']:<16} | w={w_str} | "
        f"wall={r['wall_s']:>7.3f}s java={j_str}s prune={r['pruned_pct']:>5.1f}% cv={dist_cv:.3f}"
    )


def _eval_instance(
    writer, f, suite_name, geometry, noise_type, n, d, p, delta, k, trial,
    A, B, solvers, timeout_s, MappingCls, JavaRuntimeCls, RPWMod,
    clean_w=float("nan"), compute_full_wp=False
):
    _, C_np, dist_mean, dist_cv = compute_distance_and_cost(A, B, p)
    full_wp = exact_full_wasserstein(C_np, p) if compute_full_wp else float("nan")
    X_arr = JArray(JDouble)([1.0 / n] * n)
    Y_arr = JArray(JDouble)([1.0 / n] * n)

    pruned_ref_w = None
    for method in solvers:
        if method == "RPW_Pruned":
            res = _run_icml_variant(
                "RPW_Pruned", True, n, X_arr, Y_arr, C_np, delta, p,
                MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s
            )
            res = verify_run_invariants(res, n, delta)
            if res["status"] == "OK":
                pruned_ref_w = res["w_hat"]
        elif method == "RPW_ICML_Fixed":
            res = _run_icml_variant(
                "RPW_ICML_Fixed", False, n, X_arr, Y_arr, C_np, delta, p,
                MappingCls, JavaRuntimeCls, RPWMod, k=k, timeout_s=timeout_s
            )
            res = verify_run_invariants(res, n, delta, ref_w_hat=pruned_ref_w)
        elif method == "RPW_LMR":
            res = run_lmr_baseline(
                n, X_arr, Y_arr, C_np, delta, p,
                MappingCls, JavaRuntimeCls, RPWMod, k=k
            )
            res = verify_run_invariants(res, n, delta, ref_w_hat=pruned_ref_w)
        else:
            raise ValueError(f"Unknown solver '{method}'")

        _write_row(
            writer, f, suite_name, geometry, noise_type, n, d, p, delta, k, trial,
            dist_mean, dist_cv, clean_w, full_wp, res
        )
    return pruned_ref_w


def run_suite(suite_name, args, MappingCls, JavaRuntimeCls, RPWMod):
    cfg = SUITES[suite_name]
    n_values = cfg["n_values"]
    d_values = cfg["d_values"]
    p_values = cfg["p_values"]
    delta = cfg["delta"]
    k = cfg["k"]
    trials = cfg["trials"]
    solvers = cfg["solvers"]

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    csv_path = args.out or f"results/exp_dimension_scaling_{suite_name}_{ts}.csv"

    fieldnames = [
        "suite", "geometry", "noise_type", "n", "d", "p", "delta", "k", "trial",
        "dist_mean", "dist_cv", "clean_w_hat", "full_wp", "recovery_err",
        "method", "status", "w_hat", "wall_s", "java_s",
        "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"=== Running {suite_name} ===")
        print(f"Writing results to: {csv_path}\n")

        if suite_name == "SuiteD1_AmbientConcentration":
            for n in n_values:
                for p in p_values:
                    for trial in range(trials):
                        for d in d_values:
                            rng = np.random.default_rng(10000 * trial + 100 * d + n + p)
                            A, B = generate_uniform(n, d, rng)
                            _eval_instance(
                                writer, f, suite_name, "uniform", "clean",
                                n, d, p, delta, k, trial, A, B, solvers,
                                args.timeout, MappingCls, JavaRuntimeCls, RPWMod
                            )

        elif suite_name == "SuiteD2_IntrinsicVsAmbient":
            n = n_values[0]
            p = p_values[0]
            geometries = ["uniform", "structured_fraction", "embedded_manifold"]
            for trial in range(trials):
                for d in d_values:
                    for geom in geometries:
                        rng = np.random.default_rng(20000 * trial + 100 * d + len(geom))
                        if geom == "uniform":
                            A, B = generate_uniform(n, d, rng)
                        elif geom == "structured_fraction":
                            A, B = generate_structured_fraction(n, d, rng, struct_frac=0.125)
                        else:
                            A, B = generate_embedded_manifold(n, d, rng, intrinsic_d=2)
                        _eval_instance(
                            writer, f, suite_name, geom, "clean",
                            n, d, p, delta, k, trial, A, B, solvers,
                            args.timeout, MappingCls, JavaRuntimeCls, RPWMod
                        )

            # Real-world high-d benchmark: sklearn load_digits (d = 64) vs uniform (d = 64)
            for trial in range(trials):
                rng = np.random.default_rng(30000 + trial)
                n_dig, A_dig, B_dig = generate_digits_dataset(rng, max_per_class=175)
                _eval_instance(
                    writer, f, suite_name, "digits_real", "clean",
                    n_dig, 64, p, delta, k, trial, A_dig, B_dig, solvers,
                    args.timeout, MappingCls, JavaRuntimeCls, RPWMod
                )
                A_u64, B_u64 = generate_uniform(n_dig, 64, rng)
                _eval_instance(
                    writer, f, suite_name, "uniform_matched_n", "clean",
                    n_dig, 64, p, delta, k, trial, A_u64, B_u64, solvers,
                    args.timeout, MappingCls, JavaRuntimeCls, RPWMod
                )

        elif suite_name == "SuiteD3_NoiseRobustness":
            n = n_values[0]
            p = p_values[0]
            geometries = ["uniform", "embedded_manifold"]
            for trial in range(trials):
                for d in d_values:
                    for geom in geometries:
                        rng = np.random.default_rng(40000 * trial + 100 * d + len(geom))
                        if geom == "uniform":
                            A, B_clean = generate_uniform(n, d, rng)
                        else:
                            A, B_clean = generate_embedded_manifold(n, d, rng, intrinsic_d=2)

                        # 1. Clean baseline
                        clean_w = _eval_instance(
                            writer, f, suite_name, geom, "clean",
                            n, d, p, delta, k, trial, A, B_clean, solvers,
                            args.timeout, MappingCls, JavaRuntimeCls, RPWMod,
                            compute_full_wp=True
                        )

                        # 2. Sparse 10% outlier perturbation
                        B_out = B_clean.copy()
                        n_out = max(1, int(round(0.10 * n)))
                        out_idx = rng.choice(n, size=n_out, replace=False)
                        B_out[out_idx] = rng.uniform(0.95, 1.0, size=(n_out, d))
                        _eval_instance(
                            writer, f, suite_name, geom, "outlier_10pct",
                            n, d, p, delta, k, trial, A, B_out, solvers,
                            args.timeout, MappingCls, JavaRuntimeCls, RPWMod,
                            clean_w=clean_w if clean_w is not None else float("nan"),
                            compute_full_wp=True
                        )

                        # 3. Dense additive Gaussian static N(0, 0.08^2 I_d) on all points
                        B_stat = B_clean + rng.normal(0.0, 0.08, size=(n, d))
                        _eval_instance(
                            writer, f, suite_name, geom, "dense_static",
                            n, d, p, delta, k, trial, A, B_stat, solvers,
                            args.timeout, MappingCls, JavaRuntimeCls, RPWMod,
                            clean_w=clean_w if clean_w is not None else float("nan"),
                            compute_full_wp=True
                        )
        print()


def main():
    args = parse_args()
    if args.list_suites:
        print("Available dimension-scaling suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg["aliases"])
            print(f"  - {canonical:<30} | aliases: {aliases}")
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
