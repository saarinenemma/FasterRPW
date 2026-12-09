import math
"""
FILE: experiments/exp_k_sensitivity.py
PURPOSE: Outlier-penalty parameter (k) phase-transition and fixed-k graceful-degradation
         benchmark comparing RPW_ICML and RPW_Pruned across synthetic snow-contaminated
         crescents and stray-stroke MNIST point clouds. (Note: k is the canonical outlier
         penalty in (k(1-alpha))^p across the RPW literature, corresponding to rho in some
         broader unbalanced OT formulations.)
INTERNAL DEPENDENCIES:
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py
REFERENCED BY:
  - experiments/jobs/local_6_k_sensitivity.sh
  - experiments/jobs/arc_6_k_sensitivity.sbatch
  - experiments/plot_k_sensitivity.py
  - tests/test_experiments_smoke.py
ENTRY POINT / MAIN API:
  - main() CLI: python -u experiments/exp_k_sensitivity.py --suite local
"""

import argparse
import csv
import gc
import os
import sys
import time
from datetime import datetime

import numpy as np
from scipy.spatial.distance import cdist

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

import faster_rpw
from experiments._solver_wrappers import run_bin_icml, run_fixed_icml, run_pruned_icml
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
from faster_rpw.solver import RPW_ICML, RPW_Pruned, get_last_telemetry, solve_with_timeout


def generate_crescent_with_snow(n: int, eta: float, seed: int):
    """Generate clean 2D crescent target B and source A with fraction eta of uniform snow outliers."""
    rng = np.random.default_rng(seed)
    n_out = int(round(n * eta))
    n_in = n - n_out

    # Clean target crescent B in [0.15, 0.85]^2
    theta_b = rng.uniform(0.15 * np.pi, 1.15 * np.pi, size=n)
    r_b = 0.28 + rng.normal(0.0, 0.018, size=n)
    B = np.column_stack([0.48 + r_b * np.cos(theta_b), 0.45 + r_b * np.sin(theta_b)])

    # Inlier source points slightly shifted from crescent
    theta_a = rng.uniform(0.15 * np.pi, 1.15 * np.pi, size=n_in)
    r_a = 0.31 + rng.normal(0.0, 0.018, size=n_in)
    A_in = np.column_stack([0.46 + r_a * np.cos(theta_a), 0.47 + r_a * np.sin(theta_a)])

    # Snow outliers scattered far from crescent
    if n_out > 0:
        outliers = []
        while len(outliers) < n_out:
            cand = rng.uniform(0.02, 0.98, size=(n_out * 3, 2))
            dists = np.min(np.linalg.norm(cand[:, None, :] - B[None, :, :], axis=2), axis=1)
            valid = cand[dists > 0.22]
            outliers.extend(valid.tolist())
        A_out = np.array(outliers[:n_out], dtype=np.float64)
        A = np.vstack([A_in, A_out])
    else:
        A = A_in

    is_outlier = np.zeros(n, dtype=bool)
    if n_out > 0:
        is_outlier[n_in:] = True

    perm = rng.permutation(n)
    return A[perm], B, is_outlier[perm]


def generate_synthetic_digits_with_smudge(n: int, eta: float, seed: int):
    """Generate 2D digit-'3' vs digit-'8' point clouds with fraction eta of corner smudge outliers."""
    rng = np.random.default_rng(seed)
    n_out = int(round(n * eta))
    n_in = n - n_out

    # Target '8': two stacked loops
    n_top = n // 2
    n_bot = n - n_top
    t1 = rng.uniform(0, 2 * np.pi, size=n_top)
    t2 = rng.uniform(0, 2 * np.pi, size=n_bot)
    B_top = np.column_stack([0.52 + 0.13 * np.cos(t1), 0.66 + 0.14 * np.sin(t1)])
    B_bot = np.column_stack([0.52 + 0.15 * np.cos(t2), 0.34 + 0.16 * np.sin(t2)])
    B = np.vstack([B_top, B_bot]) + rng.normal(0.0, 0.012, size=(n, 2))

    # Source '3': two right-facing arcs
    n_in_top = n_in // 2
    n_in_bot = n_in - n_in_top
    a1 = rng.uniform(-0.65 * np.pi, 0.65 * np.pi, size=n_in_top)
    a2 = rng.uniform(-0.65 * np.pi, 0.65 * np.pi, size=n_in_bot)
    A_top = np.column_stack([0.50 + 0.14 * np.cos(a1), 0.66 + 0.14 * np.sin(a1)])
    A_bot = np.column_stack([0.50 + 0.16 * np.cos(a2), 0.34 + 0.16 * np.sin(a2)])
    A_in = np.vstack([A_top, A_bot]) + rng.normal(0.0, 0.012, size=(n_in, 2))

    if n_out > 0:
        A_out = rng.normal(loc=[0.12, 0.85], scale=0.035, size=(n_out, 2))
        A = np.vstack([A_in, A_out])
    else:
        A = A_in

    is_outlier = np.zeros(n, dtype=bool)
    if n_out > 0:
        is_outlier[n_in:] = True

    perm = rng.permutation(n)
    return A[perm], B, is_outlier[perm]


def compute_outlier_metrics(plan_info: dict, is_outlier: np.ndarray, n: int):
    """Compute matched mass alpha, unmatched fraction, and outlier detection Precision/Recall/F1."""
    rows = plan_info["src_idx"]
    masses = plan_info["mass"]
    row_mass = np.zeros(n, dtype=np.float64)
    if len(rows) > 0:
        np.add.at(row_mass, rows, masses)

    total_mass = float(np.sum(row_mass))
    unmatched_frac = max(0.0, 1.0 - total_mass)

    # A point i with uniform weight 1/n is classified as rejected if < 50% of its mass was transported
    pred_outlier = row_mass < (0.5 / n)
    true_pos = int(np.sum(pred_outlier & is_outlier))
    false_pos = int(np.sum(pred_outlier & (~is_outlier)))
    false_neg = int(np.sum((~pred_outlier) & is_outlier))

    if np.sum(is_outlier) == 0:
        precision = 1.0 if false_pos == 0 else 0.0
        recall = 1.0
        f1 = precision
    else:
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0.0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return total_mass, unmatched_frac, precision, recall, f1


# Config tuple: (dataset, n, p, delta, eta_list, k_list, trials)
SUITES = {
    "Suite_K_Sweep": [
        ("crescent_snow", 250, 2, 0.02, [0.0, 0.10, 0.25], [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.5, 5.0], 2),
        ("digits_smudge", 250, 2, 0.02, [0.0, 0.10, 0.25], [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.5, 5.0], 2),
    ],
    "Suite_Outlier_Spike": [
        ("crescent_snow", 300, 2, 0.02, [0.0, 0.05, 0.10, 0.15, 0.20, 0.25], [0.35, 0.65], 2),
        ("digits_smudge", 300, 2, 0.02, [0.0, 0.05, 0.10, 0.15, 0.20, 0.25], [0.35, 0.65], 2),
    ],
}

SUITE_ALIASES = {
    "smoke": ["Suite_K_Sweep"],
    "local": ["Suite_K_Sweep", "Suite_Outlier_Spike"],
    "cluster": ["Suite_K_Sweep", "Suite_Outlier_Spike"],
    "all": ["Suite_K_Sweep", "Suite_Outlier_Spike"],
}


def resolve_suite_names(requested):
    suite_meta = {
        k: {
            "configs": v,
            "aliases": [al for al, targets in SUITE_ALIASES.items() if k in targets],
        }
        for k, v in SUITES.items()
    }
    return _resolve_suites(suite_meta, requested)


def main():
    parser = argparse.ArgumentParser(description="Outlier-penalty (k) sensitivity & robustness benchmark.")
    parser.add_argument("--suite", nargs="+", default=["local"], help="Suites or aliases: smoke, local, cluster, all")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx8g"), help="JVM max heap size")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-call solver timeout in seconds")
    parser.add_argument("--out", default=None, help="Optional explicit CSV output path")
    args = parser.parse_args()

    is_smoke = "smoke" in [s.lower() for s in args.suite]
    selected_suites = resolve_suite_names(args.suite)

    faster_rpw.ensure_jvm(args.heap)

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    suite_tag = "smoke" if is_smoke else ("all" if len(selected_suites) == len(SUITES) else "_".join(selected_suites))
    csv_path = args.out or f"results/exp_k_sensitivity_{suite_tag}_{ts}.csv"

    fieldnames = [
        "suite", "dataset", "n", "p", "delta", "eta_true", "k", "trial",
        "method", "status", "w_hat", "alpha_matched", "unmatched_frac",
        "outlier_precision", "outlier_recall", "outlier_f1",
        "wall_s", "pruned_pct", "guesses", "bigint_guesses", "gt_iters", "rss_mb",
    ]

    methods = [
        ("RPW_ICML_Fixed", RPW_ICML),
        ("RPW_Pruned", RPW_Pruned),
    ]

    print(f"=== RPW k-Sensitivity & Outlier Robustness Benchmark ===")
    print(f"Suites: {selected_suites} | Heap: {args.heap} | Output: {csv_path}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for suite_name in selected_suites:
            configs = SUITES[suite_name]
            if is_smoke:
                configs = [("crescent_snow", 60, 2, 0.05, [0.15], [0.20, 1.0], 1)]

            for dataset, n, p, delta, eta_list, k_list, trials in configs:
                for eta in eta_list:
                    for trial in range(trials):
                        seed = 20260 + trial * 97 + int(round(eta * 1000))
                        if dataset == "crescent_snow":
                            A, B, is_outlier = generate_crescent_with_snow(n, eta, seed)
                        else:
                            A, B, is_outlier = generate_synthetic_digits_with_smudge(n, eta, seed)

                        wA = np.full(n, 1.0 / n, dtype=np.float64)
                        wB = np.full(n, 1.0 / n, dtype=np.float64)
                        C = np.ascontiguousarray((cdist(A, B, metric="euclidean") / math.sqrt(A.shape[1])) ** p, dtype=np.float64)

                        for k_val in k_list:
                            for method_name, solver_fn in methods:
                                gc.collect()
                                t0 = time.perf_counter()
                                try:
                                    res = solve_with_timeout(
                                        solver_fn,
                                        args.timeout,
                                        n,
                                        wA,
                                        wB,
                                        C=C,
                                        p=p,
                                        k=k_val,
                                        delta=delta,
                                        return_plan=True,
                                    )
                                    wall_s = time.perf_counter() - t0
                                    w_hat, _alpha_solver, plan_info = res
                                    tel = get_last_telemetry()
                                    alpha_m, unm_f, prec, rec, f1 = compute_outlier_metrics(plan_info, is_outlier, n)
                                    status = "OK"
                                except TimeoutError:
                                    wall_s = time.perf_counter() - t0
                                    w_hat = float("nan")
                                    alpha_m = unm_f = prec = rec = f1 = float("nan")
                                    tel = {"pruned_pct": 0.0, "guesses": 0, "bigint_guesses": 0, "gt_iters": 0}
                                    status = "TIMEOUT"

                                row = {
                                    "suite": suite_name,
                                    "dataset": dataset,
                                    "n": n,
                                    "p": p,
                                    "delta": delta,
                                    "eta_true": round(eta, 4),
                                    "k": round(k_val, 4),
                                    "trial": trial,
                                    "method": method_name,
                                    "status": status,
                                    "w_hat": f"{w_hat:.6f}" if status == "OK" else "",
                                    "alpha_matched": f"{alpha_m:.6f}" if status == "OK" else "",
                                    "unmatched_frac": f"{unm_f:.6f}" if status == "OK" else "",
                                    "outlier_precision": f"{prec:.4f}" if status == "OK" else "",
                                    "outlier_recall": f"{rec:.4f}" if status == "OK" else "",
                                    "outlier_f1": f"{f1:.4f}" if status == "OK" else "",
                                    "wall_s": f"{wall_s:.4f}",
                                    "pruned_pct": f"{tel['pruned_pct']:.2f}",
                                    "guesses": tel["guesses"],
                                    "bigint_guesses": tel["bigint_guesses"],
                                    "gt_iters": tel["gt_iters"],
                                    "rss_mb": f"{get_python_rss_mb():.1f}",
                                }
                                writer.writerow(row)
                                f.flush()
                                print(
                                    f"{suite_name:<19} | {dataset:<13} | eta={eta:4.2f} k={k_val:4.2f} | "
                                    f"{method_name:<14} | {status:<7} | RPW={w_hat:6.4f} unm={unm_f:5.1%} "
                                    f"F1={f1:4.2f} | {wall_s:5.3f}s pruned={tel['pruned_pct']:4.1f}%"
                                )

    print(f"Done. Results saved to {csv_path}")


if __name__ == "__main__":
    main()
