"""
================================================================================
FILE: experiments/benchmark_icml_repro.py
PURPOSE:
  Reproduces ICML 2025 benchmark suites (Suite_OracleCheck, Suite_Fig2_DependenceOnP, Suite_Fig3_DependenceOnD) comparing Exact_RPW_LP, RPW_Pruned, RPW_ICML_Fixed, RPW_ICML_PubRepo (isolated subprocess), RPW_LMR, and Approx_FixedAlpha_PW.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- experiments/_solver_wrappers.py
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/plot_benchmark_repro.py
  - experiments/run_overnight.sh
  - experiments/jobs/local_1_icml_repro.sh
  - experiments/jobs/arc_1_icml_repro.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --suite [oracle|fig2|fig3|all], --normalize/--no-normalize, --heap, --pub-dir, --pub-timeout, --skip-n5000, --out, --list-suites.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/benchmark_icml_repro.py

Strict reproduction of the ICML 2025 Appendix C experiments (Lahn, Raghvendra,
Saarinen, & Shirzadian, 2025) across all available solvers:
  1. RPW_Pruned           : Lossless feasibility-pruned 64-bit / BigInteger solver
  2. RPW_ICML_Fixed       : Unpruned 64-bit / BigInteger ICML 2025 solver (Section 4.2)
  3. RPW_ICML_PubRepo     : Untouched May 29, 2025 publication snapshot in ../FasterRPW-pub
                            (auto-provisioned and verified at tag v1.0-icml2025-pub / aa7947f;
                             executed in an isolated subprocess to prevent JVM class collisions)
  4. RPW_LMR              : Raghvendra et al. (2024) LMR-based RPW baseline
  5. Approx_FixedAlpha_PW : Approximate fixed-alpha partial p-Wasserstein at alpha = 1 - w_hat
  6. Exact_RPW_LP         : Exact (p, k)-RPW oracle via HiGHS linear programming (for n <= 150)

Paper Suites (Appendix C, HalfSpace [0, 0.5]x[0, 1] vs [0.5, 1]x[0, 1]):
  - Suite_OracleCheck        (alias: oracle) : Exactness & delta-slack verification (n=100, p=2,3,4)
  - Suite_Fig2_DependenceOnP (alias: fig2)   : Appendix C Fig. 2: n in {1000, 2000, 5000}, p in {2, 3, 4}, delta=0.1
  - Suite_Fig3_DependenceOnD (alias: fig3)   : Appendix C Fig. 3: n=1000, p=3, delta in {0.10, 0.08, 0.06, 0.04}

Normalization:
  - Default (--no-normalize): Raw Euclidean ground distance ||a - b||_2^p, matching the
    original ICML 2025 code (with 64-bit/BigInteger overflow protection).
  - Optional (--normalize)  : Diameter-normalized (||a - b||_2 / sqrt(d))^p <= 1, matching
    Section 1 theoretical diameter scaling.

Examples:
  python -u experiments/benchmark_icml_repro.py
  python -u experiments/benchmark_icml_repro.py --normalize
  python -u experiments/benchmark_icml_repro.py --suite oracle fig3 --heap -Xmx12g
"""

from __future__ import annotations

import os
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
from experiments._solver_wrappers import (
    ensure_pub_snapshot,
    get_jvm_used_mb,
    _run_icml_variant,
    run_pruned_icml,
    run_bin_icml,
    run_fixed_icml,
    run_lmr_baseline,
    run_pub_subprocess,
)
import sys
import csv
import json
import math
import time
import ctypes
import argparse
import tempfile
import subprocess
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist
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
    "oracle": "Suite_OracleCheck",
    "suite_oraclecheck": "Suite_OracleCheck",
    "fig2": "Suite_Fig2_DependenceOnP",
    "p": "Suite_Fig2_DependenceOnP",
    "suite_fig2_dependenceonp": "Suite_Fig2_DependenceOnP",
    "fig3": "Suite_Fig3_DependenceOnD",
    "delta": "Suite_Fig3_DependenceOnD",
    "suite_fig3_dependenceond": "Suite_Fig3_DependenceOnD",
}

ALL_SUITES = [
    "Suite_OracleCheck",
    "Suite_Fig2_DependenceOnP",
    "Suite_Fig3_DependenceOnD",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Strict ICML 2025 Appendix C benchmark reproduction across all solvers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        "-s",
        nargs="*",
        default=None,
        help=(
            "Suite(s) to execute: Suite_OracleCheck (oracle), "
            "Suite_Fig2_DependenceOnP (fig2), Suite_Fig3_DependenceOnD (fig3). "
            "Omit to run all."
        ),
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Divide Euclidean ground distances by sqrt(d) so diam(A U B) <= 1 "
            "(default: False, matching raw Euclidean ||a - b||_2^p in ICML Appendix C)."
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
        default=float(os.environ.get("PUB_TIMEOUT", "120.0")),
        help="Per-trial timeout in seconds for RPW_ICML_PubRepo (default: 120.0).",
    )
    parser.add_argument(
        "--skip-n5000",
        action="store_true",
        help="Skip n=5000 configs in Fig. 2 for a fast smoke run.",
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
        if name.strip().lower() == "all":
            for s in ALL_SUITES:
                if s not in selected:
                    selected.append(s)
            continue
        canonical = SUITE_ALIASES.get(name.strip().lower())
        if canonical is None:
            valid_list = ", ".join(ALL_SUITES)
            raise ValueError(f"Unknown suite '{name}'. Valid suites: {valid_list}")
        if canonical not in selected:
            selected.append(canonical)
    return selected


# ==============================================================================
# 3. ICML APPENDIX C HALF-SPACE DATA GENERATOR & COST MATRIX
# ==============================================================================

def generate_icml_half_space(n, d=2, rng=None):
    """
    Exact ICML 2025 Appendix C data distribution:
    n points drawn uniformly from the left half [0, 0.5] x [0, 1]^(d-1) and
    n points drawn uniformly from the right half [0.5, 1.0] x [0, 1]^(d-1).
    """
    if rng is None:
        rng = np.random.default_rng()
    A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    return A, B


def compute_cost_matrix(A, B, p, normalize=False):
    """
    Computes pairwise ground costs d(a, b)^p:
      - normalize=False (default): raw Euclidean ||a - b||_2^p (matches ICML repo)
      - normalize=True           : diameter-normalized (||a - b||_2 / sqrt(d))^p <= 1
    """
    D = cdist(A, B, metric="euclidean")
    if normalize:
        D = D / math.sqrt(A.shape[1])
    return np.power(D, p)


# ==============================================================================
# 4. INSTRUMENTED SOLVER WRAPPERS (64-BIT + BIGINT + PRUNING TELEMETRY)
# ==============================================================================

def run_approx_fixed_alpha_pw(n, X_arr, Y_arr, C_np, target_alpha, delta, p, MappingCls, JavaRuntimeCls, RPWMod):
    """Approximate fixed-alpha partial p-Wasserstein W_{p, alpha} at alpha = 1 - w_hat."""
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    eps = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / eps if max_c > 0.0 else 4.0 / eps
    s1 = alphaa * n

    t_m0 = time.perf_counter()
    C_java = RPWMod._to_java_2d_double(C_np)
    marshal_s = time.perf_counter() - t_m0

    gtSolver = None
    APinfo = None
    try:
        if s1 > RPWMod.INT32_SAFE_MAX or (max_c * alphaa) > RPWMod.INT64_SAFE_MAX:
            raise OverflowError("INT64_SCALE_LIM")

        gtSolver = MappingCls(
            n, X_arr, Y_arr, C_java, eps, float(s1), float(1.0 / alphaa),
            n ** 2, False, p, float("inf"), False
        )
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
        "bigint_guesses": 0,
        "pruned_pct": 0.0,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": peak_jvm_delta,
        "rss_mb": get_python_rss_mb(),
    }


def run_exact_rpw_lp(C_np, p, k=1.0, tol=1e-7):
    """Exact (p, k)-RPW oracle via HiGHS linear programming (tractable for n <= 150)."""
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
        "bigint_guesses": 0,
        "pruned_pct": 0.0,
        "gt_iters": 0,
        "ap_len": 0,
        "jvm_mb": 0.0,
        "rss_mb": get_python_rss_mb(),
    }


# ==============================================================================
# 5. STRICT ICML 2025 APPENDIX C SUITE REGISTRY
# ==============================================================================

def get_suite_configs(skip_n5000=False):
    """
    Returns dictionary mapping canonical suite name -> list of experiment configs.
    Tuple format:
      (dataset, n, d, p, delta, k, trials, do_exact, do_pub, do_lmr, do_fa)
    """
    fig2_cfgs = [
        # Figure 2(a): n = 1000, delta = 0.1, p in {2, 3, 4}
        ("half_space", 1000, 2, 2, 0.10, 1.0, 3, False, True,  True, True),
        ("half_space", 1000, 2, 3, 0.10, 1.0, 3, False, True,  True, True),
        ("half_space", 1000, 2, 4, 0.10, 1.0, 3, False, True,  True, True),
        # Figure 2(b): n = 2000, delta = 0.1, p in {2, 3, 4}
        ("half_space", 2000, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
        ("half_space", 2000, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
        ("half_space", 2000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
    ]
    if not skip_n5000:
        # Figure 2(c): n = 5000, delta = 0.1, p in {2, 3, 4}
        fig2_cfgs.extend([
            ("half_space", 5000, 2, 2, 0.10, 1.0, 2, False, False, True, True),
            ("half_space", 5000, 2, 3, 0.10, 1.0, 2, False, False, True, True),
            ("half_space", 5000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ])

    return {
        "Suite_OracleCheck": [
            ("half_space", 100, 2, 2, 0.05, 1.0, 2, True, True, True, True),
            ("half_space", 100, 2, 3, 0.05, 1.0, 2, True, True, True, True),
            ("half_space", 100, 2, 4, 0.05, 1.0, 2, True, True, True, True),
        ],
        "Suite_Fig2_DependenceOnP": fig2_cfgs,
        "Suite_Fig3_DependenceOnD": [
            # Figure 3: n = 1000, p = 3, delta in {0.10, 0.08, 0.06, 0.04}
            ("half_space", 1000, 2, 3, 0.10, 1.0, 3, False, True, True, True),
            ("half_space", 1000, 2, 3, 0.08, 1.0, 3, False, True, True, True),
            ("half_space", 1000, 2, 3, 0.06, 1.0, 3, False, True, True, True),
            ("half_space", 1000, 2, 3, 0.04, 1.0, 3, False, True, True, True),
        ],
    }


SUITES = get_suite_configs(skip_n5000=False)


def run_benchmark_suite(args):
    if args.list_suites:
        print("Available ICML 2025 reproduction suites:")
        for s_name, cfgs in get_suite_configs(args.skip_n5000).items():
            aliases = [k for k, v in SUITE_ALIASES.items() if v == s_name and k != s_name.lower()]
            print(f"  - {s_name:<26} ({len(cfgs):>2} configs) | aliases: {', '.join(aliases)}")
        return

    selected_suites = resolve_selected_suites(args.suite)
    suite_map = {k: ([c for c in v if c[1] != 5000] if args.skip_n5000 else list(v)) for k, v in SUITES.items()}

    any_pub_enabled = any(cfg[8] for s in selected_suites for cfg in suite_map[s])
    if any_pub_enabled:
        args.pub_dir = ensure_pub_snapshot(args.pub_dir)

    import faster_rpw
    from faster_rpw import solver as RPWMod

    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    from java.lang import Runtime as JavaRuntimeCls  # type: ignore[import-not-found]

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    suite_tag = "all" if len(selected_suites) == len(ALL_SUITES) else "_".join(selected_suites)
    norm_tag = "norm" if args.normalize else "raw"
    csv_path = args.out or f"results/benchmark_icml_repro_{norm_tag}_{suite_tag}_{ts}.csv"

    fieldnames = [
        "suite", "dataset", "normalized", "n", "d", "p", "delta", "k", "trial",
        "method", "status", "w_hat", "exact_w", "abs_err", "within_delta",
        "wall_s", "java_s", "marshal_s", "cost_mat_s",
        "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    pub_32bit_broken_p = set()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"Suites: {', '.join(selected_suites)}")
        print(f"NORMALIZE_DIAM={args.normalize} | JVM_HEAP={args.heap} | PUB_REPO_DIR={args.pub_dir}")
        print(f"Writing detailed benchmark results to: {csv_path}\n")
        header = (
            f"{'Suite':<24} | {'n':>4} {'p':>1} {'del':>4} | {'Method':<20} | "
            f"{'Status':<15} | {'w_hat':>7} {'Err':>8} | {'Wall(s)':>7} {'Prune%':>6} {'BigInt':>6} {'Iters':>7}"
        )
        print(header)
        print("-" * len(header))

        for suite in selected_suites:
            for dataset, n, d, p, delta, k_val, trials, do_exact, do_pub, do_lmr, do_fa in suite_map[suite]:
                for trial in range(trials):
                    rng = np.random.default_rng(1000 * trial + n + 17 * p + int(100 * delta))
                    A, B = generate_icml_half_space(n, d=d, rng=rng)
                    X_arr = JArray(JDouble)([1.0 / n] * n)
                    Y_arr = JArray(JDouble)([1.0 / n] * n)

                    tc0 = time.perf_counter()
                    C_np = compute_cost_matrix(A, B, p=p, normalize=args.normalize)
                    cost_mat_s = time.perf_counter() - tc0

                    exact_w = float("nan")
                    results = []

                    if do_exact:
                        res_ex = run_exact_rpw_lp(C_np, p=p, k=k_val)
                        exact_w = res_ex["w_hat"]
                        results.append(res_ex)

                    res_pruned = run_pruned_icml(
                        n, X_arr, Y_arr, C_np, delta=delta, p=p,
                        MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod, k=k_val
                    )
                    results.append(res_pruned)

                    res_fixed = run_fixed_icml(
                        n, X_arr, Y_arr, C_np, delta=delta, p=p,
                        MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod, k=k_val
                    )
                    results.append(res_fixed)

                    # Invariant check: RPW_Pruned and RPW_ICML_Fixed differ only by GT tie-breaking (<< delta)
                    if res_pruned["status"] == "OK" and res_fixed["status"] == "OK":
                        diff = abs(res_pruned["w_hat"] - res_fixed["w_hat"])
                        if diff > delta:
                            raise AssertionError(
                                f"Pruning divergence exceeds delta at {dataset} n={n}, p={p}, delta={delta}: "
                                f"RPW_Pruned={res_pruned['w_hat']:.6f} vs RPW_ICML_Fixed={res_fixed['w_hat']:.6f} (diff={diff:.3e})"
                            )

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
                                "bigint_guesses": -1,
                                "pruned_pct": 0.0,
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

                    if do_fa and res_pruned["status"] == "OK":
                        target_alpha = max(0.02, 1.0 - (res_pruned["w_hat"] / k_val))
                        res_fa = run_approx_fixed_alpha_pw(
                            n, X_arr, Y_arr, C_np, target_alpha, delta=delta, p=p,
                            MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod
                        )
                        results.append(res_fa)

                    for r in results:
                        abs_err = (
                            abs(r["w_hat"] - exact_w)
                            if not (math.isnan(exact_w) or math.isnan(r["w_hat"]))
                            else float("nan")
                        )
                        within_delta = bool(abs_err <= delta + 1e-6) if not math.isnan(abs_err) else ""
                        row = {
                            "suite": suite,
                            "dataset": dataset,
                            "normalized": args.normalize,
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
                            "bigint_guesses": r["bigint_guesses"],
                            "pruned_pct": r["pruned_pct"],
                            "gt_iters": r["gt_iters"],
                            "ap_len": r["ap_len"],
                            "jvm_mb": round(r["jvm_mb"], 2) if not math.isnan(r["jvm_mb"]) else "nan",
                            "rss_mb": round(r["rss_mb"], 2),
                        }
                        writer.writerow(row)
                        f.flush()

                        err_str = f"{abs_err:.1e}" if not math.isnan(abs_err) else "   -    "
                        w_str = f"{r['w_hat']:.4f}" if not math.isnan(r["w_hat"]) else "  nan  "
                        pr_str = f"{r['pruned_pct']:>5.1f}%" if r["method"] == "RPW_Pruned" else "   -  "
                        bi_str = f"{r['bigint_guesses']:>6d}" if r["bigint_guesses"] >= 0 else "     -"
                        print(
                            f"{suite:<24} | {n:>4} {p:>1} {delta:>4.2f} | {r['method']:<20} | "
                            f"{r['status']:<15} | {w_str:>7} {err_str:>8} | {r['wall_s']:>7.3f} "
                            f"{pr_str} {bi_str} {r['gt_iters']:>7d}"
                        )


if __name__ == "__main__":
    run_benchmark_suite(parse_args())
