"""
benchmark_icml_repro.py
Modular, reproducible benchmark suite comparing:
  1. RPW_ICML_Fixed       : Patched 64-bit JAR + exact ICML 2025 Python wrapper
  2. RPW_ICML_PubRepo     : Untouched May 29, 2025 publication snapshot in ../FasterRPW-pub
                            (auto-provisioned and verified at tag v1.0-icml2025-pub / aa7947f;
                             executed in an isolated subprocess to prevent JVM class collisions)
  3. RPW_LMR              : Raghvendra et al. (2024) LMR-based RPW baseline
  4. Approx_FixedAlpha_PW : Approximate fixed-alpha partial p-Wasserstein at alpha = 1 - w_hat
  5. Exact_RPW_LP         : Exact (p, k)-RPW oracle via HiGHS linear programming (for n <= 200)

Available Suites (pass one or more via --suite, or omit to run all):
  - SuiteA_ExactOracle   (alias: oracle)      : Exactness & delta-slack verification vs. HiGHS LP
  - SuiteB1_HalfSpace    (alias: half_space)  : Thorough sweep on HalfSpace_2D across n, p, delta
  - SuiteB2_Uniform      (alias: uniform)     : Thorough sweep on Uniform_2D across n, p, delta
  - SuiteD_Adversarial   (alias: adversarial) : Worst-case stress tests (large w*, tiny w*, ties, steep k)
  - SuiteE_MNIST         (alias: mnist)       : Real-world 2D MNIST handwritten digit point clouds

Examples:
  python -u benchmark_icml_repro.py
  python -u benchmark_icml_repro.py --suite oracle
  python -u benchmark_icml_repro.py --suite uniform adversarial mnist --heap -Xmx12g
"""

import os
import sys
import csv
import gzip
import json
import math
import time
import ctypes
import argparse
import tempfile
import subprocess
import urllib.request
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import truncnorm
from scipy.optimize import linprog

import jpype
import jpype.imports
from jpype import JArray, JDouble


# ==============================================================================
# 1. CLI CONFIGURATION, SUITE ALIASES & PUBLICATION SNAPSHOT CONSTANTS
# ==============================================================================

PUB_TAG = "v1.0-icml2025-pub"
PUB_COMMIT_SHA = "aa7947f"

SUITE_ALIASES = {
    "oracle": "SuiteA_ExactOracle",
    "suitea": "SuiteA_ExactOracle",
    "suitea_exactoracle": "SuiteA_ExactOracle",
    "half_space": "SuiteB1_HalfSpace",
    "halfspace": "SuiteB1_HalfSpace",
    "suiteb1": "SuiteB1_HalfSpace",
    "suiteb1_halfspace": "SuiteB1_HalfSpace",
    "uniform": "SuiteB2_Uniform",
    "suiteb2": "SuiteB2_Uniform",
    "suiteb2_uniform": "SuiteB2_Uniform",
    "adversarial": "SuiteD_Adversarial",
    "adv": "SuiteD_Adversarial",
    "suited": "SuiteD_Adversarial",
    "suited_adversarial": "SuiteD_Adversarial",
    "mnist": "SuiteE_MNIST",
    "suitee": "SuiteE_MNIST",
    "suitee_mnist": "SuiteE_MNIST",
}

ALL_SUITES = [
    "SuiteA_ExactOracle",
    "SuiteB1_HalfSpace",
    "SuiteB2_Uniform",
    "SuiteD_Adversarial",
    "SuiteE_MNIST",
]

INT64_SAFE_MAX = 9.0e18


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproducible benchmark suite for (p, k)-RPW solvers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        "-s",
        nargs="*",
        default=None,
        help=(
            "Suite(s) to execute: SuiteA_ExactOracle (oracle), SuiteB1_HalfSpace (half_space), "
            "SuiteB2_Uniform (uniform), SuiteD_Adversarial (adversarial), SuiteE_MNIST (mnist). "
            "Omit to run all."
        ),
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
        default=float(os.environ.get("PUB_TIMEOUT", "60.0")),
        help="Per-trial timeout in seconds for RPW_ICML_PubRepo (default: 60.0).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Custom output CSV path (default: auto-timestamped file in results/).",
    )
    parser.add_argument(
        "--list-suites",
        action="store_true",
        help="List available benchmark suites and exit.",
    )
    return parser.parse_args()


def resolve_selected_suites(raw_suites):
    if not raw_suites:
        return list(ALL_SUITES)
    selected = []
    for name in raw_suites:
        canonical = SUITE_ALIASES.get(name.strip().lower())
        if canonical is None:
            valid_list = ", ".join(ALL_SUITES)
            raise ValueError(f"Unknown suite '{name}'. Valid suites: {valid_list}")
        if canonical not in selected:
            selected.append(canonical)
    return selected


def ensure_pub_snapshot(pub_repo_dir, tag=PUB_TAG, expected_sha=PUB_COMMIT_SHA):
    """
    Guarantees that `pub_repo_dir` exists and is checked out at the exact immutable
    publication snapshot (`v1.0-icml2025-pub` / `aa7947f`).
    If `pub_repo_dir` is missing, automatically creates a detached git worktree at `tag`.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    abs_pub_dir = os.path.abspath(pub_repo_dir)

    if not os.path.exists(abs_pub_dir):
        print(f"[PubRepo] '{pub_repo_dir}' not found. Auto-creating git worktree at {tag} ({expected_sha})...")
        subprocess.run(
            ["git", "-C", repo_root, "fetch", "--tags", "--quiet"],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", repo_root, "worktree", "prune"],
            check=False,
            capture_output=True,
        )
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


# ==============================================================================
# 2. CROSS-PLATFORM MEMORY & TELEMETRY HELPERS
# ==============================================================================

def get_python_rss_mb():
    """Current peak process RSS in MB (Linux/macOS via resource; Windows via ctypes psapi)."""
    if resource is not None:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        except Exception:
            return 0.0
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
    """Current JVM used heap memory in MB after GC."""
    rt = java_runtime_cls.getRuntime()
    rt.gc()
    return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)


# ==============================================================================
# 3. STANDARD, ADVERSARIAL & REAL-WORLD (MNIST) DATA GENERATORS
# ==============================================================================

_MNIST_CACHE = None


def load_mnist_images_cached(cache_path="data/mnist_test.npz"):
    """Downloads and caches the 10,000 MNIST test images (28x28) as a lightweight .npz."""
    global _MNIST_CACHE
    if _MNIST_CACHE is not None:
        return _MNIST_CACHE

    if os.path.exists(cache_path):
        data = np.load(cache_path)
        _MNIST_CACHE = (data["images"], data["labels"])
        return _MNIST_CACHE

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        "images": "t10k-images-idx3-ubyte.gz",
        "labels": "t10k-labels-idx1-ubyte.gz",
    }
    raw = {}
    for key, fname in files.items():
        with urllib.request.urlopen(base_url + fname, timeout=30) as resp:
            raw[key] = gzip.decompress(resp.read())

    images = np.frombuffer(raw["images"], dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    labels = np.frombuffer(raw["labels"], dtype=np.uint8, offset=8)
    np.savez_compressed(cache_path, images=images, labels=labels)
    _MNIST_CACHE = (images, labels)
    return _MNIST_CACHE


def sample_mnist_digit_cloud(img_28x28, n, rng):
    """
    Converts a 28x28 grayscale MNIST digit into an n-point 2D cloud in [0, 1]^2
    by sampling pixel centers proportional to ink intensity + uniform sub-pixel jitter.
    """
    weights = img_28x28.astype(np.float64).ravel()
    total = weights.sum()
    probs = weights / total if total > 0 else np.full_like(weights, 1.0 / weights.size)
    flat_idx = rng.choice(weights.size, size=n, replace=True, p=probs)
    rows, cols = np.divmod(flat_idx, 28)
    x = (cols + rng.uniform(0.0, 1.0, size=n)) / 28.0
    y = ((27 - rows) + rng.uniform(0.0, 1.0, size=n)) / 28.0
    return np.column_stack([x, y])


def generate_dataset(n, d, mode="half_space", rng=None):
    """
    Standard, Adversarial, and Real-World point distributions in [0, 1]^d:
      Standard:
        - 'half_space'       : A in [0, 0.5] x [0, 1]^(d-1), B in [0.5, 1.0] x [0, 1]^(d-1)
        - 'uniform'          : A, B uniform in [0, 1]^d (unit square/hypercube)
        - 'normal'           : A, B truncated normal in [0, 1]^d, mean=0.5, std=0.4
      Adversarial (worst-case stress tests for RPW_ICML_Fixed):
        - 'adv_far_clusters' : 90% mass at opposite corners (w* ~ 0.90 -> max outer grid steps)
        - 'adv_tiny_w_star'  : 97.5% identical points, 2.5% far outliers (w* ~ delta/4 -> min s2)
        - 'adv_tied_grid'    : Points snapped to 4x4 grid (massive cost ties / GT degeneracy)
        - 'adv_bimodal_steep': Bimodal clusters designed for steep k = 0.25 intersection
      Real-World (2D MNIST Handwritten Digits):
        - 'mnist_same'       : Two distinct handwritten '3' digits
        - 'mnist_diff'       : Handwritten '3' vs. handwritten '8'
        - 'mnist_outlier'    : Handwritten '3' vs. '3' corrupted with 12% corner ink smudge
    """
    if rng is None:
        rng = np.random.default_rng()

    if mode == "half_space":
        A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
        B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])

    elif mode == "uniform":
        A = rng.uniform(0.0, 1.0, size=(n, d))
        B = rng.uniform(0.0, 1.0, size=(n, d))

    elif mode == "normal":
        a_l, a_u = (0.0 - 0.5) / 0.4, (1.0 - 0.5) / 0.4
        A = truncnorm.rvs(a_l, a_u, loc=0.5, scale=0.4, size=(n, d), random_state=rng)
        B = truncnorm.rvs(a_l, a_u, loc=0.5, scale=0.4, size=(n, d), random_state=rng)

    elif mode == "adv_far_clusters":
        n_in = max(1, int(round(0.10 * n)))
        n_out = n - n_in
        A = np.vstack([rng.uniform(0.0, 0.02, size=(n_in, d)), rng.uniform(0.0, 0.02, size=(n_out, d))])
        B = np.vstack([rng.uniform(0.0, 0.02, size=(n_in, d)), rng.uniform(0.98, 1.0, size=(n_out, d))])

    elif mode == "adv_tiny_w_star":
        n_out = max(1, int(round(0.025 * n)))
        n_in = n - n_out
        shared = rng.uniform(0.2, 0.8, size=(n_in, d))
        A = np.vstack([shared, np.zeros((n_out, d))])
        B = np.vstack([shared.copy(), np.ones((n_out, d))])

    elif mode == "adv_tied_grid":
        grid_vals = np.array([0.0, 0.33, 0.66, 1.0])
        A = rng.choice(grid_vals, size=(n, d))
        B = rng.choice(grid_vals, size=(n, d))

    elif mode == "adv_bimodal_steep":
        n_half = n // 2
        A = np.clip(np.vstack([
            rng.normal(0.20, 0.02, size=(n_half, d)),
            rng.normal(0.75, 0.02, size=(n - n_half, d)),
        ]), 0.0, 1.0)
        B = np.clip(np.vstack([
            rng.normal(0.25, 0.02, size=(n_half, d)),
            rng.normal(0.95, 0.02, size=(n - n_half, d)),
        ]), 0.0, 1.0)

    elif mode in ("mnist_same", "mnist_diff", "mnist_outlier"):
        if d != 2:
            raise ValueError(f"Dataset '{mode}' requires d=2 (got d={d}).")
        images, labels = load_mnist_images_cached()
        idx_3 = np.where(labels == 3)[0]
        idx_8 = np.where(labels == 8)[0]
        if mode == "mnist_same":
            i1, i2 = rng.choice(idx_3, size=2, replace=False)
            A = sample_mnist_digit_cloud(images[i1], n, rng)
            B = sample_mnist_digit_cloud(images[i2], n, rng)
        elif mode == "mnist_diff":
            i1 = rng.choice(idx_3)
            i2 = rng.choice(idx_8)
            A = sample_mnist_digit_cloud(images[i1], n, rng)
            B = sample_mnist_digit_cloud(images[i2], n, rng)
        elif mode == "mnist_outlier":
            i1, i2 = rng.choice(idx_3, size=2, replace=False)
            A = sample_mnist_digit_cloud(images[i1], n, rng)
            n_clean = int(round(0.88 * n))
            B_clean = sample_mnist_digit_cloud(images[i2], n_clean, rng)
            B_smudge = rng.uniform(0.02, 0.12, size=(n - n_clean, 2))
            B = np.vstack([B_clean, B_smudge])

    else:
        raise ValueError(f"Unknown dataset mode: {mode}")

    return A, B


def compute_cost_matrix_fast(A, B, p):
    """Exact match to utils.compute_euclidean_distances(A, B, p): (||a - b||_2 / sqrt(d))^p."""
    d = A.shape[1]
    D = cdist(A, B, metric="euclidean") / math.sqrt(d)
    return np.power(D, p)


# ==============================================================================
# 4. SOLVER WRAPPERS WITH FULL INSTRUMENTATION, OVERFLOW GUARD & EXPLICIT GC
# ==============================================================================

def run_fixed_icml(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    """Instrumented Fixed ICML 2025 solver (64-bit JAR + exact Section 4.2 parameters)."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t_total_0 = time.perf_counter()

    max_c = float(np.max(C_np))
    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_s = time.perf_counter() - t_m0

    s1 = (2.0 * p * n) / delta
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    min_val = 1.0
    guess = delta / 4.0
    java_internal_s = 0.0
    total_gt_iters = 0
    total_ap_len = 0
    guesses_run = 0
    peak_jvm_delta = 0.0
    status = "OK"

    try:
        while guess <= min_val + delta / 4.0:
            g = math.pow(guess, p)
            s2 = (g * delta) / (2.0 * p)
            if s2 <= 0.0 or (max_c / s2) > INT64_SAFE_MAX:
                status = "INT64_SCALE_LIM"
                min_val = float("nan")
                break

            gtSolver = MappingCls(n, X_arr, Y_arr, C_java, delta, float(s1), float(s2), max_iters, True, p)
            APinfo = np.array(gtSolver.getAPinfo())
            java_internal_s += float(gtSolver.getTimeTaken())
            total_gt_iters += int(gtSolver.getIterations())
            total_ap_len += int(gtSolver.getAPLengths())
            guesses_run += 1

            rt = JavaRuntimeCls.getRuntime()
            curr_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            peak_jvm_delta = max(peak_jvm_delta, curr_mb - jvm_before)
            del gtSolver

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
                    alpha = RPWMod.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                    res = 1.0 - alpha
                    if min_val > res:
                        min_val = res

            guess += delta / 4.0

    except Exception as e:
        err_name = type(e).__name__
        status = "OOM" if "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name else f"ERR:{err_name}"
        min_val = float("nan")
    finally:
        del C_java
        JavaRuntimeCls.getRuntime().gc()

    wall_s = time.perf_counter() - t_total_0
    return {
        "method": "RPW_ICML_Fixed",
        "status": status,
        "w_hat": float(min_val),
        "wall_s": wall_s,
        "java_s": java_internal_s,
        "marshal_s": marshal_s,
        "guesses": guesses_run,
        "gt_iters": total_gt_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, peak_jvm_delta),
        "rss_mb": get_python_rss_mb(),
    }


def run_lmr_baseline(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    """Instrumented Raghvendra et al. (2024) RPW_LMR baseline with OOM protection & GC cleanup."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    new_delta = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / new_delta
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_s = time.perf_counter() - t_m0

    gtSolver = None
    APinfo = None
    try:
        if (max_c * alphaa) > INT64_SAFE_MAX or s1 > INT64_SAFE_MAX:
            raise OverflowError("INT64_SCALE_LIM")

        gtSolver = MappingCls(n, X_arr, Y_arr, C_java, new_delta, float(s1), float(1.0 / alphaa), n ** 2, False, p)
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
        "marshal_s": marshal_s,
        "guesses": 1,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": peak_jvm_delta,
        "rss_mb": get_python_rss_mb(),
    }


def run_approx_fixed_alpha_pw(n, X_arr, Y_arr, C_np, target_alpha, delta, p, MappingCls, JavaRuntimeCls):
    """Approximate fixed-alpha partial p-Wasserstein W_{p, alpha} at alpha = 1 - w_hat."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    eps = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / eps
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    marshal_s = time.perf_counter() - t_m0

    gtSolver = None
    APinfo = None
    try:
        if (max_c * alphaa) > INT64_SAFE_MAX or s1 > INT64_SAFE_MAX:
            raise OverflowError("INT64_SCALE_LIM")

        gtSolver = MappingCls(n, X_arr, Y_arr, C_java, eps, float(s1), float(1.0 / alphaa), n ** 2, False, p)
        APinfo = np.array(gtSolver.getAPinfo())
        java_s = float(gtSolver.getTimeTaken())
        gt_iters = int(gtSolver.getIterations())
        ap_len = int(gtSolver.getAPLengths())

        rt = JavaRuntimeCls.getRuntime()
        peak_jvm_delta = max(0.0, ((rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)) - jvm_before)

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

        status = "OK"
    except Exception as e:
        err_name = type(e).__name__
        status = "OOM" if "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name else f"ERR:{err_name}"
        wp_partial = float("nan")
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
        "method": "Approx_FixedAlpha_PW",
        "status": status,
        "w_hat": wp_partial,
        "wall_s": wall_s,
        "java_s": java_s,
        "marshal_s": marshal_s,
        "guesses": 1,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": peak_jvm_delta,
        "rss_mb": get_python_rss_mb(),
    }


def run_pub_subprocess(n, C_np, delta, p, k=1.0, pub_repo_dir="../FasterRPW-pub", timeout_s=60.0):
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
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": float("nan"),
            "rss_mb": 0.0,
        }

    tmp_npy = os.path.join(tempfile.gettempdir(), f"rpw_pub_C_{os.getpid()}.npy")
    np.save(tmp_npy, C_np)

    worker_code = f"""
import os, sys, json, time
import numpy as np

os.chdir({os.path.abspath(pub_repo_dir)!r})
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
    "rss_mb": 0.0,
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
            "status": f"TIMEOUT(>{int(timeout_s)}s)",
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


def run_exact_rpw_lp(C_np, p, k=1.0, tol=1e-7):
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
    for _ in range(28):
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
        "guesses": 28,
        "gt_iters": 0,
        "ap_len": 0,
        "jvm_mb": 0.0,
        "rss_mb": get_python_rss_mb(),
    }


# ==============================================================================
# 5. MODULAR SUITE REGISTRY
# ==============================================================================

def get_suite_configs():
    """
    Returns dictionary mapping canonical suite name -> list of experiment configs.
    Tuple format:
      (dataset, n, d, p, delta, k, trials, do_exact, do_pub, do_lmr, do_fa)
    """
    return {
        "SuiteA_ExactOracle": [
            ("half_space", 80, 2, 2, 0.05, 1.0, 2, True, True, True, True),
            ("half_space", 80, 2, 3, 0.05, 1.0, 2, True, True, True, True),
            ("half_space", 80, 2, 4, 0.05, 1.0, 2, True, True, True, True),
            ("uniform",    80, 2, 2, 0.05, 1.0, 2, True, True, True, True),
            ("uniform",    80, 2, 3, 0.05, 1.0, 2, True, True, True, True),
            ("uniform",    80, 2, 4, 0.05, 1.0, 2, True, True, True, True),
        ],
        "SuiteB1_HalfSpace": [
            ("half_space", 500,  2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("half_space", 500,  2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("half_space", 500,  2, 4, 0.10, 1.0, 2, False, True,  True, True),
            ("half_space", 1000, 2, 2, 0.10, 1.0, 3, False, True,  True, True),
            ("half_space", 1000, 2, 3, 0.10, 1.0, 3, False, True,  True, True),
            ("half_space", 1000, 2, 4, 0.10, 1.0, 3, False, True,  True, True),
            ("half_space", 1000, 2, 3, 0.08, 1.0, 2, False, True,  True, False),
            ("half_space", 1000, 2, 3, 0.06, 1.0, 2, False, True,  True, False),
            ("half_space", 1000, 2, 3, 0.04, 1.0, 2, False, True,  True, False),
            ("half_space", 2000, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("half_space", 2000, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("half_space", 2000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
        "SuiteB2_Uniform": [
            ("uniform", 500,  2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 500,  2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 500,  2, 4, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 1000, 2, 2, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 3, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 4, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 3, 0.08, 1.0, 2, False, True,  True, False),
            ("uniform", 1000, 2, 3, 0.06, 1.0, 2, False, True,  True, False),
            ("uniform", 1000, 2, 3, 0.04, 1.0, 2, False, True,  True, False),
            ("uniform", 2000, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 2000, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 2000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
        "SuiteD_Adversarial": [
            # Oracle-verified adversarial cases (n = 80) across all 5 methods
            ("adv_far_clusters",  80, 2, 3, 0.05, 1.00, 2, True, True, True, True),
            ("adv_far_clusters",  80, 2, 4, 0.05, 1.00, 2, True, True, True, True),
            ("adv_tiny_w_star",   80, 2, 3, 0.05, 1.00, 2, True, True, True, True),
            ("adv_tiny_w_star",   80, 2, 4, 0.05, 1.00, 2, True, True, True, True),
            ("adv_tied_grid",     80, 2, 3, 0.20, 1.00, 2, True, True, True, True),
            ("adv_bimodal_steep", 80, 2, 3, 0.05, 0.25, 2, True, True, True, True),
            # Medium-scale adversarial stress tests (n = 600)
            ("adv_far_clusters",  600, 2, 3, 0.05, 1.00, 2, False, True, True, True),
            ("adv_tiny_w_star",   600, 2, 3, 0.05, 1.00, 2, False, True, True, True),
            ("adv_tied_grid",     600, 2, 3, 0.10, 1.00, 2, False, True, True, True),
            ("adv_bimodal_steep", 600, 2, 3, 0.05, 0.25, 2, False, True, True, True),
        ],
        "SuiteE_MNIST": [
            # Exact LP oracle check on real handwritten digit point clouds (n = 80)
            ("mnist_same",     80, 2, 3, 0.05, 1.0, 2, True,  True, True, True),
            ("mnist_diff",     80, 2, 3, 0.05, 1.0, 2, True,  True, True, True),
            ("mnist_outlier",  80, 2, 3, 0.05, 1.0, 2, True,  True, True, True),
            # High-resolution digit point clouds (n = 600, 1200) across p = 2, 3, 4
            ("mnist_diff",    600, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",    600, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",    600, 2, 4, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",   1200, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",   1200, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
    }


def run_benchmark_suite(args):
    if args.list_suites:
        print("Available suites:")
        for s_name, cfgs in get_suite_configs().items():
            aliases = [k for k, v in SUITE_ALIASES.items() if v == s_name and k != s_name.lower()]
            print(f"  - {s_name:<20} ({len(cfgs):>2} configs) | aliases: {', '.join(aliases)}")
        return

    selected_suites = resolve_selected_suites(args.suite)
    suite_map = get_suite_configs()

    any_pub_enabled = any(
        cfg[8]  # do_pub flag
        for s in selected_suites
        for cfg in suite_map[s]
    )
    if any_pub_enabled:
        args.pub_dir = ensure_pub_snapshot(args.pub_dir)

    import faster_rpw
    from faster_rpw import solver as RPWMod

    faster_rpw.ensure_jvm(args.heap)

    MappingCls = jpype.JClass("optimaltransport.Mapping")
    from java.lang import Runtime as JavaRuntimeCls # type: ignore[import-not-found]

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    suite_tag = "all" if len(selected_suites) == len(ALL_SUITES) else "_".join(selected_suites)
    csv_path = args.out or f"results/benchmark_icml_repro_{suite_tag}_{ts}.csv"

    fieldnames = [
        "suite", "dataset", "n", "d", "p", "delta", "k", "trial",
        "method", "status", "w_hat", "exact_w", "abs_err", "within_delta",
        "wall_s", "java_s", "marshal_s", "cost_mat_s",
        "guesses", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    pub_32bit_broken_p = set()

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"Suites: {', '.join(selected_suites)}")
        print(f"JVM_HEAP={args.heap} | PUB_REPO_DIR={args.pub_dir} | PUB_TIMEOUT={args.pub_timeout}s")
        print(f"Writing detailed benchmark results to: {csv_path}\n")
        header = (
            f"{'Suite':<18} | {'Dataset':<17} | {'n':>4} {'p':>1} {'del':>4} | {'Method':<20} | "
            f"{'Status':<15} | {'w_hat':>7} {'Err':>8} | {'Wall(s)':>7} {'Guesses':>7} {'Iters':>7} {'JVM(MB)':>7}"
        )
        print(header)
        print("-" * len(header))

        for suite in selected_suites:
            for dataset, n, d, p, delta, k_val, trials, do_exact, do_pub, do_lmr, do_fa in suite_map[suite]:
                for trial in range(trials):
                    rng = np.random.default_rng(1000 * trial + n + 17 * p + int(100 * delta))
                    A, B = generate_dataset(n, d, mode=dataset, rng=rng)
                    X_arr = JArray(JDouble)([1.0 / n] * n)
                    Y_arr = JArray(JDouble)([1.0 / n] * n)

                    tc0 = time.perf_counter()
                    C_np = compute_cost_matrix_fast(A, B, p)
                    cost_mat_s = time.perf_counter() - tc0

                    exact_w = float("nan")
                    results = []

                    if do_exact:
                        res_ex = run_exact_rpw_lp(C_np, p=p, k=k_val)
                        exact_w = res_ex["w_hat"]
                        results.append(res_ex)

                    res_fixed = run_fixed_icml(
                        n, X_arr, Y_arr, C_np, delta=delta, p=p,
                        MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod, k=k_val
                    )
                    results.append(res_fixed)

                    if do_pub:
                        if p in pub_32bit_broken_p and n > 200:
                            res_pub = {
                                "method": "RPW_ICML_PubRepo",
                                "status": "SKIP(32b_OVF)",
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
                        else:
                            res_pub = run_pub_subprocess(
                                n, C_np, delta=delta, p=p, k=k_val,
                                pub_repo_dir=args.pub_dir, timeout_s=args.pub_timeout
                            )
                            if res_pub["status"] != "OK" and n <= 200:
                                pub_32bit_broken_p.add(p)
                        results.append(res_pub)

                    if do_lmr:
                        res_lmr = run_lmr_baseline(
                            n, X_arr, Y_arr, C_np, delta=delta, p=p,
                            MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod, k=k_val
                        )
                        results.append(res_lmr)

                    if do_fa and res_fixed["status"] == "OK":
                        target_alpha = max(0.02, 1.0 - res_fixed["w_hat"])
                        res_fa = run_approx_fixed_alpha_pw(
                            n, X_arr, Y_arr, C_np, target_alpha, delta=delta, p=p,
                            MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls
                        )
                        results.append(res_fa)

                    for r in results:
                        abs_err = abs(r["w_hat"] - exact_w) if not (math.isnan(exact_w) or math.isnan(r["w_hat"])) else float("nan")
                        within_delta = bool(abs_err <= delta + 1e-6) if not math.isnan(abs_err) else ""
                        row = {
                            "suite": suite,
                            "dataset": dataset,
                            "n": n,
                            "d": d,
                            "p": p,
                            "delta": delta,
                            "k": k_val,
                            "trial": trial,
                            "method": r["method"],
                            "status": r["status"],
                            "w_hat": round(r["w_hat"], 6) if not math.isnan(r["w_hat"]) else "nan",
                            "exact_w": round(exact_w, 6) if not math.isnan(exact_w) else "nan",
                            "abs_err": f"{abs_err:.3e}" if not math.isnan(abs_err) else "nan",
                            "within_delta": within_delta,
                            "wall_s": round(r["wall_s"], 4),
                            "java_s": round(r["java_s"], 4) if not math.isnan(r["java_s"]) else "nan",
                            "marshal_s": round(r["marshal_s"], 4) if not math.isnan(r["marshal_s"]) else "nan",
                            "cost_mat_s": round(cost_mat_s, 4),
                            "guesses": r["guesses"],
                            "gt_iters": r["gt_iters"],
                            "ap_len": r["ap_len"],
                            "jvm_mb": round(r["jvm_mb"], 2) if not math.isnan(r["jvm_mb"]) else "nan",
                            "rss_mb": round(r["rss_mb"], 2),
                        }
                        writer.writerow(row)
                        f.flush()

                        err_str = f"{abs_err:.1e}" if not math.isnan(abs_err) else "   -    "
                        w_str = f"{r['w_hat']:.4f}" if not math.isnan(r["w_hat"]) else "  nan  "
                        m_str = f"{r['jvm_mb']:>7.1f}" if not math.isnan(r["jvm_mb"]) else "    nan"
                        print(
                            f"{suite:<18} | {dataset:<17} | {n:>4} {p:>1} {delta:>4.2f} | {r['method']:<20} | "
                            f"{r['status']:<15} | {w_str:>7} {err_str:>8} | {r['wall_s']:>7.3f} {r['guesses']:>7d} "
                            f"{r['gt_iters']:>7d} {m_str}"
                        )


if __name__ == "__main__":
    run_benchmark_suite(parse_args())