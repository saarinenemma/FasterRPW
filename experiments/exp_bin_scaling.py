"""
================================================================================
FILE: experiments/exp_bin_scaling.py
PURPOSE:
  Benchmarks tube-trapping bisection (RPW_Bin) against linear grid search
  (RPW_Pruned and RPW_ICML_Fixed) across fine additive tolerances delta in
  [0.005, 0.2], exponent scaling (p in {2, 4, 8}), and outlier regimes to
  quantify the O(log(1/delta)) vs. O(1/delta) outer-guess collapse.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - experiments/_solver_wrappers.py

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/plot_bin_scaling.py
  - experiments/jobs/local_8_bin_scaling.sh
  - experiments/jobs/arc_8_bin_scaling.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/exp_bin_scaling.py --suite [delta|highp|outliers|all]
================================================================================
"""

import argparse
import csv
import math
import os
import sys
from datetime import datetime

import jpype
from jpype import JArray, JDouble
import numpy as np
from scipy.spatial.distance import cdist

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
from experiments._solver_wrappers import (
    run_bin_icml,
    run_fixed_icml,
    run_pruned_icml,
    verify_run_invariants,
)

SUITES = {
    "SuiteBin1_DeltaScaling": {
        "aliases": ["delta", "bin-delta", "b1"],
        "description": "Fine-delta sweep (delta=0.2..0.005) on uniform [0,1]^2 (n=1000, p=2)",
        "dataset": "uniform",
        "n_values": [1000],
        "p_values": [2],
        "d_values": [2],
        "delta_values": [0.20, 0.10, 0.05, 0.025, 0.01, 0.005],
        "k": 1.0,
        "trials": 5,
        "solvers": ["RPW_Bin", "RPW_Pruned", "RPW_ICML_Fixed"],
    },
    "SuiteBin2_OutlierRegime": {
        "aliases": ["outliers", "bin-outliers", "b2"],
        "description": "20% outlier cluster regime across fine tolerances (n=1500, p=2, k=0.5)",
        "dataset": "outliers_20pct",
        "n_values": [1500],
        "p_values": [2],
        "d_values": [2],
        "delta_values": [0.10, 0.05, 0.02, 0.01],
        "k": 0.5,
        "trials": 5,
        "solvers": ["RPW_Bin", "RPW_Pruned"],
    },
    "SuiteBin3_HighPDelta": {
        "aliases": ["highp", "bin-highp", "b3"],
        "description": "High-exponent + fine-delta scaling (p in {2, 4, 8}, delta in {0.05, 0.01}, n=1000)",
        "dataset": "uniform",
        "n_values": [1000],
        "p_values": [2, 4, 8],
        "d_values": [3],
        "delta_values": [0.05, 0.01],
        "k": 1.0,
        "trials": 3,
        "solvers": ["RPW_Bin", "RPW_Pruned"],
    },
}

CSV_FIELDNAMES = [
    "suite", "dataset", "n", "d", "p", "delta", "k", "trial",
    "method", "status", "w_hat", "wall_s", "java_s",
    "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
]


def resolve_suite_names(requested):
    return _resolve_suites(SUITES, requested)


def parse_args():
    parser = argparse.ArgumentParser(description="RPW_Bin vs. linear grid scaling benchmark.")
    parser.add_argument("--suite", nargs="+", default=None, help="Suite name(s), aliases, or 'all'.")
    parser.add_argument("--list-suites", action="store_true", help="List available suites and exit.")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx12g"), help="JVM max heap size flag.")
    parser.add_argument("--out", default=None, help="Custom output CSV path.")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-solve timeout in seconds.")
    return parser.parse_args()


def generate_points(dataset, n, d, rng):
    if dataset == "uniform":
        return rng.uniform(0.0, 1.0, size=(n, d)), rng.uniform(0.0, 1.0, size=(n, d))
    if dataset == "outliers_20pct":
        n_out = max(1, int(0.2 * n))
        n_in = n - n_out
        A = np.vstack([
            rng.uniform(0.0, 0.35, size=(n_in, d)),
            rng.uniform(0.0, 0.15, size=(n_out, d)),
        ])
        B = np.vstack([
            rng.uniform(0.05, 0.40, size=(n_in, d)),
            rng.uniform(0.85, 1.00, size=(n_out, d)),
        ])
        return A, B
    raise ValueError(f"Unknown dataset '{dataset}'")


def run_suite(suite_name, args, MappingCls, JavaRuntimeCls):
    cfg = SUITES[suite_name]
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    script_stem = os.path.splitext(os.path.basename(__file__))[0]
    csv_path = args.out or f"results/{script_stem}_{suite_name}_{ts}.csv"
    k_val = float(cfg.get("k", 1.0))

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for n in cfg["n_values"]:
            for d in cfg["d_values"]:
                for p in cfg["p_values"]:
                    for delta in cfg["delta_values"]:
                        for trial in range(cfg["trials"]):
                            rng = np.random.default_rng(7000 * trial + 31 * n + 7 * d + p)
                            A, B = generate_points(cfg["dataset"], n, d, rng)
                            C_np = np.power(cdist(A, B, metric="euclidean") / math.sqrt(d), p)
                            X_arr = JArray(JDouble)([1.0 / n] * n)
                            Y_arr = JArray(JDouble)([1.0 / n] * n)

                            ref_w_hat = None
                            for method in cfg["solvers"]:
                                if method == "RPW_Pruned":
                                    res = run_pruned_icml(
                                        n, X_arr, Y_arr, C_np, delta, p,
                                        MappingCls, JavaRuntimeCls, RPWMod,
                                        k=k_val, timeout_s=args.timeout
                                    )
                                    if res["status"] == "OK":
                                        ref_w_hat = res["w_hat"]
                                elif method == "RPW_Bin":
                                    res = run_bin_icml(
                                        n, X_arr, Y_arr, C_np, delta, p,
                                        MappingCls, JavaRuntimeCls, RPWMod,
                                        k=k_val, enable_pruning=True, timeout_s=args.timeout
                                    )
                                elif method == "RPW_ICML_Fixed":
                                    res = run_fixed_icml(
                                        n, X_arr, Y_arr, C_np, delta, p,
                                        MappingCls, JavaRuntimeCls, RPWMod,
                                        k=k_val, timeout_s=args.timeout
                                    )
                                else:
                                    raise ValueError(f"Unsupported method '{method}'")

                                res = verify_run_invariants(res, n, delta, ref_w_hat=ref_w_hat)
                                writer.writerow({
                                    "suite": suite_name,
                                    "dataset": cfg["dataset"],
                                    "n": n,
                                    "d": d,
                                    "p": p,
                                    "delta": delta, "k": 1.0,
                                    "trial": trial,
                                    "method": res["method"],
                                    "status": res["status"],
                                    "w_hat": round(float(res["w_hat"]), 6) if not math.isnan(res["w_hat"]) else "nan",
                                    "wall_s": round(float(res["wall_s"]), 4),
                                    "java_s": round(float(res["java_s"]), 4),
                                    "guesses": int(res["guesses"]),
                                    "bigint_guesses": int(res["bigint_guesses"]),
                                    "pruned_pct": round(float(res["pruned_pct"]), 2),
                                    "gt_iters": int(res["gt_iters"]),
                                    "ap_len": int(res["ap_len"]),
                                    "jvm_mb": round(float(res["jvm_mb"]), 2),
                                    "rss_mb": round(float(res["rss_mb"]), 2),
                                })
                                f.flush()
                                print(
                                    f"[{suite_name}] n={n} d={d} p={p} delta={delta:.3f} tr={trial} "
                                    f"| {method:<14} | {res['status']} | w={res['w_hat']:.5f} "
                                    f"| guesses={res['guesses']:<3} | wall={res['wall_s']:.3f}s"
                                )
    print(f"Saved results to {csv_path}")


def main():
    args = parse_args()
    if args.list_suites:
        print("Available suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg.get("aliases", []))
            print(f"  - {canonical:<28} | aliases: {aliases}")
            print(f"      {cfg.get('description', '')}")
        return

    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    for suite_name in resolve_suite_names(args.suite):
        run_suite(suite_name, args, MappingCls, JavaRuntimeCls)


if __name__ == "__main__":
    main()
