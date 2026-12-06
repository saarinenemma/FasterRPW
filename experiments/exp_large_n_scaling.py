"""
================================================================================
FILE: experiments/exp_large_n_scaling.py
PURPOSE:
  Large-N (n=5,000 to 20,000) scalability benchmark comparing RPW_Pruned vs RPW_ICML_Fixed on low-doubling-dimension curves, surfaces, and clustered manifolds embedded in ambient dimension d=2..128, contrasted with isotropic uniform clouds.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_5_large_n.sh
  - experiments/jobs/arc_5_large_n.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --suite [local|cluster|all], --list-suites, --heap, --max-n, --out.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/exp_large_n_scaling.py

Large-N (n = 5,000 to 20,000) scalability benchmark comparing RPW_Pruned vs RPW_ICML_Fixed
across low-doubling-dimension geometries embedded in high ambient dimension d, contrasted
against isotropic full-dimensional point clouds.

Suites:
- SuiteLargeN_Local   (aliases: local, l1)   : <= 1 hr local laptop benchmark (n=5k..10k, d_int in {1,2}, d in {2,16,64})
- SuiteLargeN_Cluster (aliases: cluster, arc) : <= 24 hr NCSU ARC cluster benchmark (n=5k..20k, d_int in {1,2,3}, d in {2,32,128})

Usage:
  python -u experiments/exp_large_n_scaling.py --list-suites
  python -u experiments/exp_large_n_scaling.py --suite local --heap=-Xmx12g
  python -u experiments/exp_large_n_scaling.py --suite cluster --heap=-Xmx24g
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
import csv
import math
import time
import ctypes
import argparse
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist
import jpype
from jpype import JArray, JDouble

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod
from faster_rpw.solver import get_last_telemetry

SUITES = {
    "SuiteLargeN_Local": {
        "aliases": ["local", "l1", "default"],
        "description": "Local <=1hr large-N suite (n=5k..10k) on low-doubling-dimension curves/surfaces in d=2..64",
        "configs": [
            # (geometry, n, d_ambient, d_intrinsic, p, delta, trials)
            ("curve_1d",      5000,  2, 1, 2, 0.10, 1),
            ("curve_1d",      5000, 64, 1, 2, 0.10, 1),
            ("surface_2d",    5000,  2, 2, 2, 0.10, 1),
            ("surface_2d",    5000, 64, 2, 2, 0.10, 1),
            ("clustered_2d",  5000, 16, 2, 2, 0.10, 1),
            ("uniform_iso",   5000,  2, 2, 1, 0.10, 1),
            ("curve_1d",     10000,  2, 1, 2, 0.10, 1),
            ("curve_1d",     10000, 64, 1, 2, 0.10, 1),
            ("surface_2d",   10000,  2, 2, 2, 0.10, 1),
            ("surface_2d",   10000, 64, 2, 2, 0.10, 1),
            ("clustered_2d", 10000, 16, 2, 2, 0.10, 1),
        ],
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
    "SuiteLargeN_Cluster": {
        "aliases": ["cluster", "arc", "l2"],
        "description": "24-hr cluster large-N suite (n=5k..20k, p in {1,2,3}, d_int in {1,2,3}, d in {2,32,128})",
        "configs": [
            # 1D & 2D manifolds embedded in d=2, 32, 128 across n=5k, 10k, 15k, 20k
            ("curve_1d",      5000,   2, 1, 2, 0.10, 3),
            ("curve_1d",      5000,  32, 1, 2, 0.10, 3),
            ("curve_1d",      5000, 128, 1, 2, 0.10, 3),
            ("surface_2d",    5000,   2, 2, 2, 0.10, 3),
            ("surface_2d",    5000,  32, 2, 2, 0.10, 3),
            ("surface_2d",    5000, 128, 2, 2, 0.10, 3),
            ("manifold_3d",   5000,  32, 3, 2, 0.10, 3),
            ("uniform_iso",   5000,   2, 2, 2, 0.10, 2),
            ("curve_1d",     10000,   2, 1, 2, 0.10, 3),
            ("curve_1d",     10000,  32, 1, 2, 0.10, 3),
            ("curve_1d",     10000, 128, 1, 2, 0.10, 3),
            ("surface_2d",   10000,   2, 2, 2, 0.10, 3),
            ("surface_2d",   10000,  32, 2, 2, 0.10, 3),
            ("surface_2d",   10000, 128, 2, 2, 0.10, 3),
            ("surface_2d",   10000,  32, 2, 3, 0.10, 2),
            ("manifold_3d",  10000,  32, 3, 2, 0.10, 2),
            ("clustered_2d", 10000, 128, 2, 2, 0.10, 3),
            ("curve_1d",     15000,  32, 1, 2, 0.10, 2),
            ("surface_2d",   15000,  32, 2, 2, 0.10, 2),
            ("curve_1d",     20000,  32, 1, 2, 0.10, 2),
            ("surface_2d",   20000,  32, 2, 2, 0.10, 2),
        ],
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
}

CSV_FIELDNAMES = [
    "suite", "dataset", "n", "d", "p", "delta", "trial",
    "method", "status", "w_hat", "wall_s", "java_s",
    "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
]


def resolve_suite_names(requested):
    return _resolve_suites(SUITES, requested)


def parse_args():
    parser = argparse.ArgumentParser(description="Large-N low-doubling-dimension RPW scaling benchmark.")
    parser.add_argument("--suite", nargs="+", default=None, help="Suite name(s), aliases (local, cluster), or 'all'.")
    parser.add_argument("--list-suites", action="store_true", help="List available suites and exit.")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx12g"), help="JVM max heap size flag.")
    parser.add_argument("--max-n", type=int, default=None, help="Optional cap on n (used by smoke tests).")
    parser.add_argument("--out", default=None, help="Custom output CSV path.")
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


def random_orthonormal_basis(d_ambient, d_intrinsic, rng):
    if d_ambient == d_intrinsic:
        return np.eye(d_ambient, dtype=np.float64)
    G = rng.standard_normal((d_ambient, d_intrinsic))
    Q, _ = np.linalg.qr(G)
    return Q[:, :d_intrinsic]


def generate_low_doubling_pair(geometry, n, d_ambient, d_intrinsic, rng):
    """
    Generate source A and shifted/warped target B on a low-doubling-dimension manifold
    embedded isometrically into R^{d_ambient}, scaled cleanly into [0, 1]^{d_ambient}.
    """
    if geometry == "uniform_iso":
        A = rng.uniform(0.0, 1.0, size=(n, d_ambient))
        B = rng.uniform(0.0, 1.0, size=(n, d_ambient))
        return A, B

    Q = random_orthonormal_basis(d_ambient, d_intrinsic, rng)

    if geometry == "curve_1d":
        t_a = rng.uniform(0.0, 1.0, size=(n, 1))
        t_b = np.clip(rng.uniform(0.0, 1.0, size=(n, 1)) + 0.08, 0.0, 1.0)
        A_raw = t_a @ Q.T
        B_raw = t_b @ Q.T
    elif geometry == "surface_2d":
        u_a = rng.uniform(0.0, 1.0, size=(n, 2))
        u_b = np.clip(rng.uniform(0.0, 1.0, size=(n, 2)) + np.array([[0.06, -0.05]]), 0.0, 1.0)
        A_raw = u_a @ Q.T
        B_raw = u_b @ Q.T
    elif geometry == "manifold_3d":
        u_a = rng.uniform(0.0, 1.0, size=(n, 3))
        u_b = np.clip(rng.uniform(0.0, 1.0, size=(n, 3)) + 0.05, 0.0, 1.0)
        A_raw = u_a @ Q.T
        B_raw = u_b @ Q.T
    elif geometry == "clustered_2d":
        # 8 well-separated Gaussian clusters on a 2D subspace (very low doubling dimension)
        centers_a = rng.uniform(0.1, 0.9, size=(8, 2))
        centers_b = np.clip(centers_a + rng.normal(0.0, 0.04, size=(8, 2)), 0.05, 0.95)
        idx_a = rng.integers(0, 8, size=n)
        idx_b = rng.integers(0, 8, size=n)
        u_a = centers_a[idx_a] + rng.normal(0.0, 0.015, size=(n, 2))
        u_b = centers_b[idx_b] + rng.normal(0.0, 0.015, size=(n, 2))
        A_raw = u_a @ Q.T
        B_raw = u_b @ Q.T
    else:
        raise ValueError(f"Unknown geometry '{geometry}'")

    # Affine-normalize jointly into [0, 1]^d so diameter <= sqrt(d) holds strictly
    joint = np.vstack([A_raw, B_raw])
    lo = joint.min(axis=0, keepdims=True)
    span = np.maximum(joint.max(axis=0, keepdims=True) - lo, 1e-12)
    return (A_raw - lo) / span, (B_raw - lo) / span


def run_suite(suite_name, args, MappingCls, JavaRuntimeCls):
    cfg = SUITES[suite_name]
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    csv_path = args.out or f"results/exp_large_n_{suite_name}_{ts}.csv"

    print(f"\n=== Running {suite_name} -> {csv_path} ===")
    print(f"{'Geometry':<14} {'n':>6} {'d':>4} {'d_int':>5} {'p':>2} {'tr':>2} | {'Method':<15} | {'Status':<10} | {'w_hat':>8} {'Wall(s)':>8} {'Prune%':>7}")
    print("-" * 105)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for geom, raw_n, d_amb, d_int, p, delta, trials in cfg["configs"]:
            n = min(raw_n, args.max_n) if args.max_n is not None else raw_n
            effective_trials = 1 if args.max_n is not None else trials

            for trial in range(effective_trials):
                rng = np.random.default_rng(7000 * trial + 19 * n + 11 * d_amb + 3 * d_int + p)
                A, B = generate_low_doubling_pair(geom, n, d_amb, d_int, rng)
                C_np = np.power(cdist(A, B, metric="euclidean") / math.sqrt(d_amb), p)
                X_arr = JArray(JDouble)([1.0 / n] * n)
                Y_arr = JArray(JDouble)([1.0 / n] * n)

                for method in cfg["solvers"]:
                    enable_pruning = method == "RPW_Pruned"
                    t0 = time.perf_counter()
                    try:
                        solver_fn = RPWMod.RPW_Pruned if enable_pruning else RPWMod.RPW_ICML
                        w_hat, java_s = solver_fn(
                            n, X_arr, Y_arr, C_np,
                            delta=delta, p=p,
                        )
                        wall_s = time.perf_counter() - t0
                        status = "OK"
                        w_val = round(float(w_hat), 6)
                        j_val = round(float(java_s), 4)
                        tel = get_last_telemetry()
                        guesses = tel["guesses"]
                        bigint_guesses = tel["bigint_guesses"]
                        pruned_pct = tel["pruned_pct"] if enable_pruning else 0.0
                        gt_iters = tel["gt_iters"]
                        ap_len = tel["ap_len"]
                    except Exception as exc:
                        wall_s = time.perf_counter() - t0
                        err_name = type(exc).__name__
                        status = "OOM" if "OutOfMemoryError" in str(exc) else f"ERR:{err_name}"
                        w_val, j_val = float("nan"), float("nan")
                        guesses, bigint_guesses, pruned_pct, gt_iters, ap_len = -1, -1, 0.0, -1, -1

                    rt = JavaRuntimeCls.getRuntime()
                    jvm_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
                    ds_label = f"{geom}_dint{d_int}"

                    print(f"{geom:<14} {n:>6} {d_amb:>4} {d_int:>5} {p:>2} {trial:>2} | {method:<15} | {status:<10} | {w_val:>8.4f} {wall_s:>8.2f} {pruned_pct:>6.1f}%")

                    writer.writerow({
                        "suite": suite_name,
                        "dataset": ds_label,
                        "n": n,
                        "d": d_amb,
                        "p": p,
                        "delta": delta,
                        "trial": trial,
                        "method": method,
                        "status": status,
                        "w_hat": w_val,
                        "wall_s": round(wall_s, 4),
                        "java_s": j_val,
                        "guesses": guesses,
                        "bigint_guesses": bigint_guesses,
                        "pruned_pct": pruned_pct,
                        "gt_iters": gt_iters,
                        "ap_len": ap_len,
                        "jvm_mb": round(jvm_mb, 2),
                        "rss_mb": round(get_python_rss_mb(), 2),
                    })
                    f.flush()


def main():
    args = parse_args()
    if args.list_suites:
        print("Available large-N scaling suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg.get("aliases", []))
            print(f"  - {canonical:<24} ({len(cfg['configs']):>2} configs) | aliases: {aliases}")
            print(f"      {cfg.get('description', '')}")
        return

    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    for suite_name in resolve_suite_names(args.suite):
        run_suite(suite_name, args, MappingCls, JavaRuntimeCls)


if __name__ == "__main__":
    main()
