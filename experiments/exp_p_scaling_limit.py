"""
================================================================================
FILE: experiments/exp_p_scaling_limit.py
PURPOSE:
  Exponent scaling and 64-bit overflow / BigInteger fallback benchmark (SuiteP1_HalfSpaceComparison, SuiteP1_UniformComparison, SuiteP2_UniformHighP, SuiteP2_HalfSpaceHighP, SuiteP3_FixedVsPruned) across p=1..32.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- experiments/_solver_wrappers.py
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
from experiments._solver_wrappers import (
    ensure_pub_snapshot,
    get_jvm_used_mb,
    _run_icml_variant,
    run_fixed_icml,
    run_pruned_icml,
    run_bin_icml,
    run_lmr_baseline,
    run_pub_subprocess,
    verify_run_invariants,
)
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
        "suite", "dataset", "n", "d", "p", "delta", "k", "trial",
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
                            "delta": delta, "k": 1.0,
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
