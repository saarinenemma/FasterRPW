"""
================================================================================
FILE: tests/test_rpw_invariants.py
PURPOSE:
  Automated mathematical and algorithmic regression test suite verifying the core
  metric invariants, monotonicity properties, marginal conservation, and solver
  parity of Faster-RPW (RPW_ICML vs. RPW_Pruned) across p, k, and delta regimes.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
- src/faster_rpw/__init__.py
- src/faster_rpw/solver.py

REFERENCED BY (Internal files that import/call/reference this file):
- CONTRIBUTING.md

ENTRY POINT / MAIN API:
  run_all_invariants() -> Runnable via pytest -s tests/test_rpw_invariants.py or python -u tests/test_rpw_invariants.py.
================================================================================
"""

import os
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import faster_rpw
from faster_rpw.solver import RPW_ICML, RPW_Pruned, RPW_Bin, get_last_telemetry, _eval_guess_curve


def _ground_cost(A, B, p):
    D = cdist(A, B, metric="euclidean")
    return np.ascontiguousarray(D ** p, dtype=np.float64)


def _exact_full_wasserstein_uniform(A, B, p):
    C = _ground_cost(A, B, p)
    n = A.shape[0]
    r, c = linear_sum_assignment(C)
    return float((np.sum(C[r, c]) / n) ** (1.0 / p))


def test_identity_of_indiscernibles(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    rng = np.random.default_rng(101)
    n = 45
    A = rng.uniform(0.0, 1.0, size=(n, 3))
    w = np.full(n, 1.0 / n, dtype=np.float64)
    delta = 0.01

    for p in [1, 2, 3]:
        C = _ground_cost(A, A, p)
        for k in [0.25, 1.0]:
            w_icml, _ = RPW_ICML(n, w, w, C=C, delta=delta, k=k, p=p)
            w_pruned, _ = RPW_Pruned(n, w, w, C=C, delta=delta, k=k, p=p)
            assert w_icml <= delta + 1e-9, f"Identity failed for RPW_ICML (p={p}, k={k}): {w_icml}"
            assert w_pruned <= delta + 1e-9, f"Identity failed for RPW_Pruned (p={p}, k={k}): {w_pruned}"
    print("[PASS] test_identity_of_indiscernibles")


def test_symmetry(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    rng = np.random.default_rng(202)
    n = 50
    A = rng.normal(loc=0.35, scale=0.12, size=(n, 2))
    B = rng.uniform(0.1, 0.9, size=(n, 2))
    wA = rng.dirichlet(np.ones(n))
    wB = rng.dirichlet(np.ones(n))
    delta = 0.01

    for p in [1, 2]:
        C_ab = _ground_cost(A, B, p)
        C_ba = np.ascontiguousarray(C_ab.T, dtype=np.float64)
        for k in [0.4, 1.2]:
            d_ab, _ = RPW_Pruned(n, wA, wB, C=C_ab, delta=delta, k=k, p=p)
            d_ba, _ = RPW_Pruned(n, wB, wA, C=C_ba, delta=delta, k=k, p=p)
            assert abs(d_ab - d_ba) <= delta + 1e-7, (
                f"Symmetry violated (p={p}, k={k}): d(A,B)={d_ab:.6f}, d(B,A)={d_ba:.6f}"
            )
    print("[PASS] test_symmetry")


def test_triangle_inequality(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    rng = np.random.default_rng(303)
    n = 45
    delta = 0.01
    w = np.full(n, 1.0 / n, dtype=np.float64)

    for trial in range(4):
        A = rng.uniform(0.0, 0.7, size=(n, 2))
        B = A + rng.normal(0.12, 0.05, size=(n, 2))
        C_pts = rng.uniform(0.2, 1.0, size=(n, 2))
        for p in [1, 2]:
            k = 0.65
            d_ac, _ = RPW_Pruned(n, w, w, C=_ground_cost(A, C_pts, p), delta=delta, k=k, p=p)
            d_ab, _ = RPW_Pruned(n, w, w, C=_ground_cost(A, B, p), delta=delta, k=k, p=p)
            d_bc, _ = RPW_Pruned(n, w, w, C=_ground_cost(B, C_pts, p), delta=delta, k=k, p=p)
            assert d_ac <= d_ab + d_bc + 2.0 * delta + 1e-6, (
                f"Triangle inequality violated (trial={trial}, p={p}): "
                f"d(A,C)={d_ac:.5f} > d(A,B)+d(B,C)+2d={(d_ab + d_bc + 2*delta):.5f}"
            )
    print("[PASS] test_triangle_inequality")


def test_monotonicity_in_k_and_wasserstein_bound(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    rng = np.random.default_rng(404)
    n = 55
    A = rng.uniform(0.0, 1.0, size=(n, 2))
    # Inject 20% distant outliers into B
    B = A.copy()
    B[:11] = rng.uniform(2.5, 3.5, size=(11, 2))
    w = np.full(n, 1.0 / n, dtype=np.float64)
    delta = 0.01

    for p in [1, 2]:
        C = _ground_cost(A, B, p)
        w_full = _exact_full_wasserstein_uniform(A, B, p)
        k_grid = [0.15, 0.35, 0.75, 1.5, 4.0]
        prev_dist = float("inf")
        prev_mass = -1.0
        for k in k_grid:
            dist, _, plan = RPW_Pruned(n, w, w, C=C, delta=delta, k=k, p=p, return_plan=True)
            mass = plan["total_mass"]
            assert dist <= prev_dist + 2.0 * delta + 1e-6, (
                f"RPW distance not non-increasing in k (p={p}, k={k}): {dist} > {prev_dist}"
            )
            assert mass >= prev_mass - 2.0 * delta - 1e-6, (
                f"Matched mass not non-decreasing in k (p={p}, k={k}): {mass} < {prev_mass}"
            )
            assert k * dist <= w_full + k * delta + 1e-6, (
                f"Unnormalized RPW exceeded full Wasserstein (p={p}, k={k}): {k * dist} > {w_full}"
            )
            prev_dist = dist
            prev_mass = mass
    print("[PASS] test_monotonicity_in_k_and_wasserstein_bound")


def test_icml_vs_pruned_parity_and_plan_marginals(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    rng = np.random.default_rng(505)
    n = 60
    A = rng.uniform(0.0, 1.0, size=(n, 2))
    B = rng.uniform(0.2, 1.5, size=(n, 2))
    wA = rng.dirichlet(np.ones(n) * 2.0)
    wB = rng.dirichlet(np.ones(n) * 2.0)
    delta = 0.02

    for p in [1, 2]:
        C = _ground_cost(A, B, p)
        for k in [0.3, 0.9, 2.5]:
            d_icml, _, plan_icml = RPW_ICML(n, wA, wB, C=C, delta=delta, k=k, p=p, return_plan=True)
            d_pruned, _, plan_pruned = RPW_Pruned(n, wA, wB, C=C, delta=delta, k=k, p=p, return_plan=True)
            assert abs(d_icml - d_pruned) <= delta + 1e-8, (
                f"RPW_ICML vs RPW_Pruned mismatch (p={p}, k={k}): {d_icml} vs {d_pruned}"
            )
            assert plan_pruned["pruned_pct"] > 0.0 or k >= 2.0, (
                f"RPW_Pruned failed to prune any edges at p={p}, k={k} (pruned_pct={plan_pruned['pruned_pct']})"
            )
            for label, d_val, plan in [("ICML", d_icml, plan_icml), ("Pruned", d_pruned, plan_pruned)]:
                row_sum = np.zeros(n, dtype=np.float64)
                col_sum = np.zeros(n, dtype=np.float64)
                if len(plan["src_idx"]) > 0:
                    np.add.at(row_sum, plan["src_idx"], plan["mass"])
                    np.add.at(col_sum, plan["dst_idx"], plan["mass"])
                    # Verify no pruned/infeasible edges leaked into the plan
                    if label == "Pruned":
                        max_edge_cost = float(np.max(C[plan["src_idx"], plan["dst_idx"]]))
                        prune_ceiling = float(n) * (((plan["best_guess"] + delta / 4.0) / float(k)) ** p) * (float(k) ** p) + 1e-7
                        assert max_edge_cost <= prune_ceiling, (
                            f"Pruned plan leaked infeasible edge: max_cost={max_edge_cost} > ceiling={prune_ceiling}"
                        )
                    # Verify transported plan cost obeys the RPW feasibility bound
                    plan_cost = float(np.sum(plan["mass"] * C[plan["src_idx"], plan["dst_idx"]]))
                    cost_budget = ((k * (d_val + delta)) ** p) + 1e-6
                    assert plan_cost <= cost_budget, (
                        f"{label} plan cost {plan_cost:.6f} exceeded RPW budget {cost_budget:.6f}"
                    )
                ceil_slack = (delta / (2.0 * p * n)) + 1e-7
                assert np.all(row_sum <= wB + ceil_slack), f"{label} plan exceeded row marginal"
                assert np.all(col_sum <= wA + 1e-7), f"{label} plan exceeded col marginal"
                assert np.allclose(np.minimum(row_sum, wB) + plan["unmatched_a"], wB, atol=1e-7), f"{label} row mass not conserved"
                assert abs(np.sum(plan["mass"]) - plan["total_mass"]) <= 1e-8
                expected_mass = max(0.0, 1.0 - d_val)
                assert abs(plan["total_mass"] - expected_mass) <= (1.0 / n) + delta + 1e-6, (
                    f"{label} dropped feasible mass: total_mass={plan['total_mass']:.5f} vs expected={expected_mass:.5f}"
                )
    print("[PASS] test_icml_vs_pruned_parity_and_plan_marginals")


def test_invalid_hyperparameters(heap="-Xmx4g"):
    faster_rpw.ensure_jvm(heap)
    w = np.array([0.5, 0.5], dtype=np.float64)
    C = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    for bad_k in [0.0, -0.5]:
        try:
            RPW_Pruned(2, w, w, C=C, delta=0.1, k=bad_k, p=2)
            raise AssertionError(f"Expected ValueError for k={bad_k}")
        except ValueError:
            pass
    for bad_delta in [0.0, -0.1, 1.0, 1.5]:
        try:
            RPW_Pruned(2, w, w, C=C, delta=bad_delta, k=1.0, p=2)
            raise AssertionError(f"Expected ValueError for delta={bad_delta}")
        except ValueError:
            pass
    print("[PASS] test_invalid_hyperparameters")


def test_rpw_bin_and_direction_invariant(heap="-Xmx4g"):
    import math
    import jpype

    faster_rpw.ensure_jvm(heap)
    Mapping = jpype.JClass("optimaltransport.Mapping")
    rng = np.random.default_rng(606)
    n = 50
    w = np.full(n, 1.0 / n, dtype=np.float64)

    configs = [
        ("uniform", rng.uniform(0.0, 1.0, size=(n, 2)), rng.uniform(0.0, 1.0, size=(n, 2)), 2, 1.0, 0.02),
        ("outliers", rng.uniform(0.0, 0.3, size=(n, 2)),
         np.vstack([rng.uniform(0.0, 0.3, size=(40, 2)), rng.uniform(0.9, 1.0, size=(10, 2))]), 2, 0.6, 0.02),
        ("high_p", rng.uniform(0.0, 1.0, size=(n, 3)), rng.uniform(0.0, 1.0, size=(n, 3)), 8, 1.0, 0.025),
    ]

    for label, A, B, p, k, delta in configs:
        C = _ground_cost(A, B, p)
        w_pruned, _ = RPW_Pruned(n, w, w, C=C, delta=delta, k=k, p=p)
        tel_pruned = get_last_telemetry()

        w_bin, _, plan_bin = RPW_Bin(n, w, w, C=C, delta=delta, k=k, p=p, return_plan=True)
        tel_bin = get_last_telemetry()

        assert abs(w_bin - w_pruned) <= delta + 1e-6, (
            f"RPW_Bin drift on {label} (p={p}, k={k}, delta={delta}): bin={w_bin:.6f} vs pruned={w_pruned:.6f}"
        )

        max_bisect_guesses = int(math.ceil(math.log2(2.0 / delta)))
        assert tel_bin["guesses"] <= max_bisect_guesses, (
            f"RPW_Bin exceeded logarithmic guess bound on {label}: {tel_bin['guesses']} > {max_bisect_guesses}"
        )
        assert tel_bin["guesses"] < tel_pruned["guesses"], (
            f"RPW_Bin did not reduce outer guesses vs RPW_Pruned on {label}: {tel_bin['guesses']} vs {tel_pruned['guesses']}"
        )

        row_sum = np.zeros(n, dtype=np.float64)
        col_sum = np.zeros(n, dtype=np.float64)
        if len(plan_bin["src_idx"]) > 0:
            np.add.at(row_sum, plan_bin["src_idx"], plan_bin["mass"])
            np.add.at(col_sum, plan_bin["dst_idx"], plan_bin["mass"])
        assert np.all(row_sum <= w + (delta / (p * n)) + 1e-7)
        assert np.all(col_sum <= w + 1e-7)

        delta_in = 0.5 * delta
        s1 = (2.0 * p * n) / delta_in
        max_iters = int(math.ceil((8.0 * p) / (delta_in ** 2)))
        k_pow_p = float(k) ** int(p)
        C_norm = (C / k_pow_p) if k != 1.0 else C
        C_java = jpype.JArray(jpype.JArray(jpype.JDouble))(C_norm.tolist())

        g_pt = delta / 4.0
        while g_pt <= 1.0:
            if abs(g_pt - w_pruned) > (0.5 * delta + 1e-6):
                g_scaled = (g_pt / float(k)) ** p
                s2 = (g_scaled * delta_in) / (2.0 * p)
                if s2 > 0.0:
                    solver_g = Mapping(
                        n, w, w, C_java, delta_in, float(s1), float(s2),
                        max_iters, True, p, float("inf"), True, False
                    )
                    cand_g, _, _, feas_g = _eval_guess_curve(solver_g, s1, s2, k_pow_p, p, k)
                    go_left = bool(feas_g and cand_g is not None and cand_g <= g_pt + 1e-12)
                    expected_left = bool(w_pruned < g_pt)
                    assert go_left == expected_left, (
                        f"Direction invariant violated on {label} at g={g_pt:.4f} (w*={w_pruned:.4f}): "
                        f"go_left={go_left}, expected_left={expected_left}"
                    )
            g_pt += delta / 4.0

    print("[PASS] test_rpw_bin_and_direction_invariant")


def run_all_invariants(heap="-Xmx4g"):
    test_identity_of_indiscernibles(heap=heap)
    test_symmetry(heap=heap)
    test_triangle_inequality(heap=heap)
    test_monotonicity_in_k_and_wasserstein_bound(heap=heap)
    test_icml_vs_pruned_parity_and_plan_marginals(heap=heap)
    test_invalid_hyperparameters(heap=heap)
    test_rpw_bin_and_direction_invariant(heap=heap)
    print("ALL METRIC & ALGORITHMIC INVARIANT TESTS PASSED!")


if __name__ == "__main__":
    run_all_invariants()
