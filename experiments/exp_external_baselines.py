"""
================================================================================
FILE: experiments/exp_external_baselines.py
PURPOSE:
  Head-to-head benchmark comparing RPW_Pruned and RPW_ICML_Fixed against external outlier-robust Optimal Transport baselines: Lambda-ROBOT (cost-clamped exact EMD via POT) and entropic Sinkhorn Unbalanced OT (ot.unbalanced.sinkhorn_unbalanced), with an opt-in --include-lmr flag for the ICML 2024 RPW_LMR baseline.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - experiments/_solver_wrappers.py

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_7_external.sh
  - experiments/jobs/arc_7_external.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> Parses CLI args (--suite, --list-suites, --include-lmr, --k, --heap, --out) and executes selected suites in SUITES, writing results to 19-column CSV.
================================================================================
"""

from __future__ import annotations


import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import csv
import math
import time
import argparse
from datetime import datetime

import numpy as np
from scipy.spatial.distance import cdist
import jpype
from jpype import JArray, JDouble

try:
    import ot
except ImportError:
    ot = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
from experiments._solver_wrappers import (
    run_pruned_icml,
    run_bin_icml,
    run_fixed_icml,
    run_lmr_baseline,
)

# ==============================================================================
# 1. MANDATORY MODULE-LEVEL SUITE REGISTRY
# ==============================================================================
DEFAULT_SOLVERS = [
    "RPW_Pruned",
    "RPW_ICML_Fixed",
    "Lambda_ROBOT",
    "Sinkhorn_UOT",
]

SUITES = {
    "SuiteExternal_OutlierSpike": {
        "aliases": ["outliers", "spike", "s1"],
        "description": "Clean unit-square core + 10% outlier spike across n in {500, 1000, 2000} and p in {2, 4}",
        "dataset": "outlier_spike_10pct",
        "n_values": [500, 1000, 2000],
        "p_values": [2, 4],
        "d_values": [2],
        "delta": 0.05,
        "k": 0.35,
        "outlier_frac": 0.10,
        "trials": 3,
        "solvers": list(DEFAULT_SOLVERS),
    },
    "SuiteExternal_HighP": {
        "aliases": ["highp", "p_sweep", "s2"],
        "description": "High-p scaling comparison (n=1000, p in {2, 4, 8}) on half-space + 10% noise",
        "dataset": "half_space_noisy",
        "n_values": [1000],
        "p_values": [2, 4, 8],
        "d_values": [2],
        "delta": 0.05,
        "k": 0.45,
        "outlier_frac": 0.10,
        "trials": 3,
        "solvers": list(DEFAULT_SOLVERS),
    },
    "SuiteExternal_Quick": {
        "aliases": ["quick", "smoke"],
        "description": "Fast smoke-test suite (n=100, p=2, 1 trial)",
        "dataset": "outlier_spike_10pct",
        "n_values": [100],
        "p_values": [2],
        "d_values": [2],
        "delta": 0.10,
        "k": 0.35,
        "outlier_frac": 0.10,
        "trials": 1,
        "solvers": list(DEFAULT_SOLVERS),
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
    parser = argparse.ArgumentParser(
        description="External baseline comparison: RPW_Pruned & RPW_ICML_Fixed vs Lambda-ROBOT & Sinkhorn UOT."
    )
    parser.add_argument("--suite", nargs="+", default=None, help="Suite name(s), aliases, or 'all'.")
    parser.add_argument("--list-suites", action="store_true", help="List available suites and exit.")
    parser.add_argument(
        "--include-lmr",
        action="store_true",
        default=False,
        help="Include ICML 2024 RPW_LMR heritage baseline (excluded by default).",
    )
    parser.add_argument(
        "--k",
        type=float,
        default=None,
        help="Override RPW outlier penalty k (and corresponding Lambda-ROBOT / UOT penalty scale).",
    )
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx12g"), help="JVM max heap size flag.")
    parser.add_argument(
        "--out",
        default=None,
        help="Custom output CSV path (default: results/<script>_<suite>_<ts>.csv).",
    )
    return parser.parse_args()


# ==============================================================================
# 2. SYNTHETIC OUTLIER BENCHMARK GENERATORS
# ==============================================================================
def generate_points(dataset, n, d, rng, outlier_frac=0.10):
    """
    Generate paired point clouds A, B in R^d with controlled outlier contamination.
    """
    n_out = int(round(n * outlier_frac))
    n_core = n - n_out

    if dataset == "outlier_spike_10pct":
        # Core points share a compact cluster in [0.1, 0.4]^d;
        # B has an outlier spike shifted to [0.75, 0.95]^d.
        A_core = rng.uniform(0.10, 0.40, size=(n_core, d))
        A_out = rng.uniform(0.10, 0.40, size=(n_out, d))
        B_core = A_core + rng.normal(0.0, 0.03, size=(n_core, d))
        B_core = np.clip(B_core, 0.0, 1.0)
        B_out = rng.uniform(0.75, 0.95, size=(n_out, d))
        return np.vstack([A_core, A_out]), np.vstack([B_core, B_out])

    if dataset == "half_space_noisy":
        # Left vs right half-space core + distant corner outliers in B
        A_core = np.column_stack([rng.uniform(0.0, 0.45, size=n_core), rng.uniform(0.0, 0.8, size=(n_core, d - 1))])
        B_core = np.column_stack([rng.uniform(0.55, 1.0, size=n_core), rng.uniform(0.0, 0.8, size=(n_core, d - 1))])
        A_out = rng.uniform(0.0, 0.2, size=(n_out, d))
        B_out = rng.uniform(0.85, 1.0, size=(n_out, d))
        return np.vstack([A_core, A_out]), np.vstack([B_core, B_out])

    raise ValueError(f"Unknown dataset '{dataset}'")


# ==============================================================================
# 3. EXTERNAL BASELINE WRAPPERS (LAMBDA-ROBOT & SINKHORN UOT)
# ==============================================================================
def run_lambda_robot(a, b, C_np, p, k_val):
    """
    Cost-clamped combinatorial ablation (Lambda-ROBOT style, Mukherjee et al. 2021):
      C_tilde_{ij} = min(d(a_i, b_j)^p, lambda^p) with lambda = k_val,
      solved via exact network-simplex EMD (ot.emd2) on the dense n x n matrix.
    """
    if ot is None:
        return {
            "method": "Lambda_ROBOT",
            "status": "SKIP(NO_POT)",
            "w_hat": float("nan"),
            "wall_s": 0.0,
            "java_s": 0.0,
            "guesses": -1,
            "bigint_guesses": -1,
            "pruned_pct": 0.0,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": 0.0,
            "rss_mb": get_python_rss_mb(),
        }

    lam_pow_p = float(k_val) ** p
    C_clamped = np.ascontiguousarray(np.minimum(C_np, lam_pow_p), dtype=np.float64)

    t0 = time.perf_counter()
    try:
        cost_p = float(ot.emd2(a, b, C_clamped, numItermax=500000))
        w_hat = max(0.0, cost_p) ** (1.0 / p)
        status = "OK"
    except Exception as e:
        w_hat = float("nan")
        status = f"ERR:{type(e).__name__}"

    wall_s = time.perf_counter() - t0
    return {
        "method": "Lambda_ROBOT",
        "status": status,
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": 0.0,
        "guesses": 1,
        "bigint_guesses": 0,
        "pruned_pct": 0.0,
        "gt_iters": -1,
        "ap_len": -1,
        "jvm_mb": 0.0,
        "rss_mb": get_python_rss_mb(),
    }


def run_sinkhorn_uot(a, b, C_np, p, k_val, delta):
    """
    Entropic KL-penalized Unbalanced Optimal Transport (ot.unbalanced.sinkhorn_unbalanced).
    Selects log-domain stabilization directly for p > 4 so high-p runs do not pay a
    wasted overflow pass before stabilizing.
    """
    if ot is None:
        return {
            "method": "Sinkhorn_UOT",
            "status": "SKIP(NO_POT)",
            "w_hat": float("nan"),
            "wall_s": 0.0,
            "java_s": 0.0,
            "guesses": -1,
            "bigint_guesses": -1,
            "pruned_pct": 0.0,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": 0.0,
            "rss_mb": get_python_rss_mb(),
        }

    c_scale = float(np.max(C_np))
    if c_scale <= 0.0:
        c_scale = 1.0
    M_norm = np.ascontiguousarray(C_np / c_scale, dtype=np.float64)
    reg = max(1e-3, 0.05 * float(delta))
    reg_m = (float(k_val) ** p) / c_scale
    sinkhorn_method = "sinkhorn_stabilized" if p > 4 else "sinkhorn"

    t0 = time.perf_counter()
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            pi = ot.unbalanced.sinkhorn_unbalanced(
                a, b, M_norm, reg=reg, reg_m=reg_m, method=sinkhorn_method, numItermax=2000, stopThr=1e-6
            )
            if not np.all(np.isfinite(pi)) or np.sum(pi) <= 1e-12:
                pi = ot.unbalanced.sinkhorn_unbalanced(
                    a, b, M_norm, reg=reg, reg_m=reg_m, method="sinkhorn_stabilized", numItermax=2000, stopThr=1e-6
                )

        if not np.all(np.isfinite(pi)):
            raise FloatingPointError("Non-finite Sinkhorn UOT transport plan")

        transport_cost_p = float(np.sum(pi * C_np))
        unmatched_mass = max(0.0, 1.0 - float(np.sum(pi)))
        total_obj_p = transport_cost_p + (float(k_val) ** p) * unmatched_mass
        w_hat = max(0.0, total_obj_p) ** (1.0 / p)
        status = "OK"
    except Exception as e:
        w_hat = float("nan")
        status = f"ERR:{type(e).__name__}"

    wall_s = time.perf_counter() - t0
    return {
        "method": "Sinkhorn_UOT",
        "status": status,
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": 0.0,
        "guesses": 1,
        "bigint_guesses": 0,
        "pruned_pct": 0.0,
        "gt_iters": -1,
        "ap_len": -1,
        "jvm_mb": 0.0,
        "rss_mb": get_python_rss_mb(),
    }


# ==============================================================================
# 4. SUITE EXECUTION LOOP
# ==============================================================================
def run_suite(suite_name, args, MappingCls, JavaRuntimeCls):
    cfg = SUITES[suite_name]
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    script_stem = os.path.splitext(os.path.basename(__file__))[0]
    csv_path = args.out or f"results/{script_stem}_{suite_name}_{ts}.csv"

    solvers = list(cfg["solvers"])
    if args.include_lmr and "RPW_LMR" not in solvers:
        solvers.append("RPW_LMR")

    k_val = float(args.k) if args.k is not None else float(cfg.get("k", 0.35))
    outlier_frac = float(cfg.get("outlier_frac", 0.10))

    print(f"\n=== {suite_name} | k={k_val} | Solvers={solvers} | Out={csv_path} ===")
    header = (
        f"{'n':>5} {'d':>2} {'p':>2} {'tr':>2} | {'Method':<16} | {'Status':<14} | "
        f"{'w_hat':>8} {'Wall(s)':>8} {'Java(s)':>8} {'Prune%':>7} {'BigInt':>6}"
    )
    print(header)
    print("-" * len(header))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for n in cfg["n_values"]:
            for d in cfg["d_values"]:
                for p in cfg["p_values"]:
                    for trial in range(cfg["trials"]):
                        rng = np.random.default_rng(7000 * trial + 37 * n + 11 * d + p)
                        A, B = generate_points(cfg["dataset"], n, d, rng, outlier_frac=outlier_frac)
                        D_norm = cdist(A, B, metric="euclidean") / math.sqrt(d)
                        C_np = np.power(D_norm, p)

                        a_np = np.full(n, 1.0 / n, dtype=np.float64)
                        b_np = np.full(n, 1.0 / n, dtype=np.float64)
                        X_arr = JArray(JDouble)(a_np.tolist())
                        Y_arr = JArray(JDouble)(b_np.tolist())

                        for method in solvers:
                            if method == "RPW_Pruned":
                                res = run_pruned_icml(
                                    n, X_arr, Y_arr, C_np, delta=cfg["delta"], p=p,
                                    MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls,
                                    RPWMod=RPWMod, k=k_val,
                                )
                            elif method == "RPW_ICML_Fixed":
                                res = run_fixed_icml(
                                    n, X_arr, Y_arr, C_np, delta=cfg["delta"], p=p,
                                    MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls,
                                    RPWMod=RPWMod, k=k_val,
                                )
                            elif method == "RPW_LMR":
                                res = run_lmr_baseline(
                                    n, X_arr, Y_arr, C_np, delta=cfg["delta"], p=p,
                                    MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls,
                                    RPWMod=RPWMod, k=k_val,
                                )
                            elif method == "Lambda_ROBOT":
                                res = run_lambda_robot(a_np, b_np, C_np, p=p, k_val=k_val)
                            elif method == "Sinkhorn_UOT":
                                res = run_sinkhorn_uot(a_np, b_np, C_np, p=p, k_val=k_val, delta=cfg["delta"])
                            else:
                                raise ValueError(f"Unknown solver '{method}'")

                            w_val = res["w_hat"]
                            j_val = res["java_s"]
                            jvm_val = res["jvm_mb"]

                            row = {
                                "suite": suite_name,
                                "dataset": cfg["dataset"],
                                "n": n,
                                "d": d,
                                "p": p,
                                "delta": cfg["delta"],
                                "trial": trial,
                                "method": res["method"],
                                "status": res["status"],
                                "w_hat": round(float(w_val), 6) if not math.isnan(w_val) else "nan",
                                "wall_s": round(float(res["wall_s"]), 4),
                                "java_s": round(float(j_val), 4) if not math.isnan(j_val) else "nan",
                                "guesses": res["guesses"],
                                "bigint_guesses": res["bigint_guesses"],
                                "pruned_pct": res["pruned_pct"],
                                "gt_iters": res["gt_iters"],
                                "ap_len": res["ap_len"],
                                "jvm_mb": round(float(jvm_val), 2) if not math.isnan(jvm_val) else "nan",
                                "rss_mb": round(float(res["rss_mb"]), 2),
                            }
                            writer.writerow(row)
                            f.flush()

                            w_str = f"{w_val:.4f}" if not math.isnan(w_val) else "  nan   "
                            j_str = f"{j_val:.4f}" if not math.isnan(j_val) else "  nan   "
                            pr_str = f"{res['pruned_pct']:>6.1f}%" if method == "RPW_Pruned" else "    -  "
                            bi_str = f"{res['bigint_guesses']:>6d}" if res["bigint_guesses"] >= 0 else "     -"
                            print(
                                f"{n:>5} {d:>2} {p:>2} {trial:>2} | {res['method']:<16} | {res['status']:<14} | "
                                f"{w_str:>8} {res['wall_s']:>8.4f} {j_str:>8} {pr_str} {bi_str}"
                            )


def main():
    args = parse_args()
    if args.list_suites:
        print("Available external-baseline suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg.get("aliases", []))
            print(f"  - {canonical:<28} | aliases: {aliases}")
            print(f"      {cfg.get('description', '')}")
        return

    if ot is None:
        print("[WARN] Python Optimal Transport (POT / 'ot') is not installed. Lambda_ROBOT and Sinkhorn_UOT will be skipped.")

    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    for suite_name in resolve_suite_names(args.suite):
        run_suite(suite_name, args, MappingCls, JavaRuntimeCls)


if __name__ == "__main__":
    main()