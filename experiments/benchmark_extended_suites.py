"""
================================================================================
FILE: experiments/benchmark_extended_suites.py
PURPOSE:
  Extended benchmark suites (Suite_Uniform2D, Suite_Normal2D, Suite_Adversarial, Suite_MNIST) evaluating solver runtime, error, and pruning effectiveness across diverse 2D distributions, adversarial point sets, and real MNIST digit distributions.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/plot_benchmark_repro.py
  - experiments/run_overnight.sh
  - experiments/jobs/local_2_extended.sh
  - experiments/jobs/arc_2_extended.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --suite [uniform|normal|adversarial|mnist|all], --normalize/--no-normalize, --heap, --pub-dir, --pub-timeout, --out, --list-suites.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/benchmark_extended_suites.py

Expanded benchmark suites extending ICML 2025 Appendix C across additional geometries,
adversarial worst-case stress tests, and real-world 2D MNIST handwritten digit point clouds,
comparing all available solvers:
  1. RPW_Pruned           : Lossless feasibility-pruned 64-bit / BigInteger solver
  2. RPW_ICML_Fixed       : Unpruned 64-bit / BigInteger ICML 2025 solver (Section 4.2)
  3. RPW_ICML_PubRepo     : Untouched May 29, 2025 publication snapshot in ../FasterRPW-pub
  4. RPW_LMR              : Raghvendra et al. (2024) LMR-based RPW baseline
  5. Approx_FixedAlpha_PW : Approximate fixed-alpha partial p-Wasserstein at alpha = 1 - w_hat
  6. Exact_RPW_LP         : Exact (p, k)-RPW oracle via HiGHS linear programming (for n <= 150)

Available Suites:
  - Suite_Uniform2D    (alias: uniform)     : Isotropic Uniform [0, 1]^2 across n, p, delta
  - Suite_Normal2D     (alias: normal)      : Truncated Normal in [0, 1]^2 across n, p, delta
  - Suite_Adversarial  (alias: adversarial) : Worst-case stress tests (large w*, tiny w*, ties, steep k)
  - Suite_MNIST        (alias: mnist)       : Real-world 2D MNIST handwritten digit point clouds

Examples:
  python -u experiments/benchmark_extended_suites.py
  python -u experiments/benchmark_extended_suites.py --suite adversarial mnist
  python -u experiments/benchmark_extended_suites.py --no-normalize --suite uniform
"""

from __future__ import annotations

import os
import csv
import gzip
import math
import time
import argparse
import urllib.request
from datetime import datetime

import numpy as np
from scipy.stats import truncnorm

import jpype
import jpype.imports
from jpype import JArray, JDouble

from benchmark_icml_repro import (
    ensure_pub_snapshot,
    compute_cost_matrix,
    run_pruned_icml,
    run_bin_icml,
    run_fixed_icml,
    run_lmr_baseline,
    run_approx_fixed_alpha_pw,
    run_pub_subprocess,
    run_exact_rpw_lp,
)

SUITE_ALIASES = {
    "uniform": "Suite_Uniform2D",
    "suite_uniform2d": "Suite_Uniform2D",
    "normal": "Suite_Normal2D",
    "suite_normal2d": "Suite_Normal2D",
    "adversarial": "Suite_Adversarial",
    "adv": "Suite_Adversarial",
    "suite_adversarial": "Suite_Adversarial",
    "mnist": "Suite_MNIST",
    "suite_mnist": "Suite_MNIST",
}

ALL_SUITES = [
    "Suite_Uniform2D",
    "Suite_Normal2D",
    "Suite_Adversarial",
    "Suite_MNIST",
]

_MNIST_CACHE = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extended multi-geometry, adversarial, and MNIST benchmarks for (p, k)-RPW solvers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        "-s",
        nargs="*",
        default=None,
        help=(
            "Suite(s) to execute: Suite_Uniform2D (uniform), Suite_Normal2D (normal), "
            "Suite_Adversarial (adversarial), Suite_MNIST (mnist). Omit to run all."
        ),
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Divide Euclidean ground distances by sqrt(d) so diam(A U B) <= 1 (default: True).",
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
        help="List available extended benchmark suites and exit.",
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


def load_mnist_images_cached(cache_path="data/mnist_test.npz"):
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
    weights = img_28x28.astype(np.float64).ravel()
    total = weights.sum()
    probs = weights / total if total > 0 else np.full_like(weights, 1.0 / weights.size)
    flat_idx = rng.choice(weights.size, size=n, replace=True, p=probs)
    rows, cols = np.divmod(flat_idx, 28)
    x = (cols + rng.uniform(0.0, 1.0, size=n)) / 28.0
    y = ((27 - rows) + rng.uniform(0.0, 1.0, size=n)) / 28.0
    return np.column_stack([x, y])


def generate_extended_dataset(n, d, mode, rng):
    if mode == "uniform":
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


def get_suite_configs():
    return {
        "Suite_Uniform2D": [
            ("uniform",   80, 2, 3, 0.05, 1.0, 2, True,  True,  True, True),
            ("uniform",  500, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform",  500, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform",  500, 2, 4, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 1000, 2, 2, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 3, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 4, 0.10, 1.0, 3, False, True,  True, True),
            ("uniform", 1000, 2, 3, 0.06, 1.0, 2, False, True,  True, False),
            ("uniform", 2000, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("uniform", 2000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
        "Suite_Normal2D": [
            ("normal",   80, 2, 3, 0.05, 1.0, 2, True,  True,  True, True),
            ("normal", 1000, 2, 2, 0.10, 1.0, 3, False, True,  True, True),
            ("normal", 1000, 2, 3, 0.10, 1.0, 3, False, True,  True, True),
            ("normal", 1000, 2, 4, 0.10, 1.0, 3, False, True,  True, True),
            ("normal", 2000, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("normal", 2000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
        "Suite_Adversarial": [
            ("adv_far_clusters",   80, 2, 3, 0.05, 1.00, 2, True,  True, True, True),
            ("adv_far_clusters",   80, 2, 4, 0.05, 1.00, 2, True,  True, True, True),
            ("adv_tiny_w_star",    80, 2, 3, 0.05, 1.00, 2, True,  True, True, True),
            ("adv_tiny_w_star",    80, 2, 4, 0.05, 1.00, 2, True,  True, True, True),
            ("adv_tied_grid",      80, 2, 3, 0.20, 1.00, 2, True,  True, True, True),
            ("adv_bimodal_steep",  80, 2, 3, 0.05, 0.25, 2, True,  True, True, True),
            ("adv_far_clusters",  600, 2, 3, 0.05, 1.00, 2, False, True, True, True),
            ("adv_tiny_w_star",   600, 2, 3, 0.05, 1.00, 2, False, True, True, True),
            ("adv_tied_grid",     600, 2, 3, 0.10, 1.00, 2, False, True, True, True),
            ("adv_bimodal_steep", 600, 2, 3, 0.05, 0.25, 2, False, True, True, True),
        ],
        "Suite_MNIST": [
            ("mnist_same",     80, 2, 3, 0.05, 1.0, 2, True,  True,  True, True),
            ("mnist_diff",     80, 2, 3, 0.05, 1.0, 2, True,  True,  True, True),
            ("mnist_outlier",  80, 2, 3, 0.05, 1.0, 2, True,  True,  True, True),
            ("mnist_diff",    600, 2, 2, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",    600, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",    600, 2, 4, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",   1200, 2, 3, 0.10, 1.0, 2, False, True,  True, True),
            ("mnist_diff",   1200, 2, 4, 0.10, 1.0, 2, False, False, True, True),
        ],
    }


SUITES = get_suite_configs()


def run_extended_suite(args):
    if args.list_suites:
        print("Available extended suites:")
        for s_name, cfgs in get_suite_configs().items():
            aliases = [k for k, v in SUITE_ALIASES.items() if v == s_name and k != s_name.lower()]
            print(f"  - {s_name:<20} ({len(cfgs):>2} configs) | aliases: {', '.join(aliases)}")
        return

    selected_suites = resolve_selected_suites(args.suite)
    suite_map = {k: list(v) for k, v in SUITES.items()}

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
    csv_path = args.out or f"results/benchmark_extended_{norm_tag}_{suite_tag}_{ts}.csv"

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
            f"{'Suite':<18} | {'Dataset':<17} | {'n':>4} {'p':>1} {'del':>4} | {'Method':<20} | "
            f"{'Status':<15} | {'w_hat':>7} {'Err':>8} | {'Wall(s)':>7} {'Prune%':>6} {'BigInt':>6} {'Iters':>7}"
        )
        print(header)
        print("-" * len(header))

        for suite in selected_suites:
            for dataset, n, d, p, delta, k_val, trials, do_exact, do_pub, do_lmr, do_fa in suite_map[suite]:
                for trial in range(trials):
                    rng = np.random.default_rng(1000 * trial + n + 17 * p + int(100 * delta))
                    A, B = generate_extended_dataset(n, d, mode=dataset, rng=rng)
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
                            f"{suite:<18} | {dataset:<17} | {n:>4} {p:>1} {delta:>4.2f} | {r['method']:<20} | "
                            f"{r['status']:<15} | {w_str:>7} {err_str:>8} | {r['wall_s']:>7.3f} "
                            f"{pr_str} {bi_str} {r['gt_iters']:>7d}"
                        )


if __name__ == "__main__":
    run_extended_suite(parse_args())

run_extended_suites = run_extended_suite
