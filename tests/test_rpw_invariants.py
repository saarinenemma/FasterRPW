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
        prev_dist = -float("inf")
        prev_mass = -1.0
        for k in k_grid:
            dist, _, plan = RPW_Pruned(n, w, w, C=C, delta=delta, k=k, p=p, return_plan=True)
            mass = plan["total_mass"]
            assert dist >= prev_dist - 2.0 * k * delta - 1e-6, (
                f"RPW distance not non-decreasing in k (p={p}, k={k}): {dist} < {prev_dist}"
            )
            assert mass >= prev_mass - 2.0 * delta - 1e-6, (
                f"Matched mass not non-decreasing in k (p={p}, k={k}): {mass} < {prev_mass}"
            )
            assert dist <= w_full + k * delta + 1e-6, (
                f"RPW exceeded full Wasserstein (p={p}, k={k}): {dist} > {w_full}"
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
            d_pruned, _, plan_pruned = RPW_Pruned(n, wA, wB, C=C, delta=delta, k=k, p=p, return_plan=True, collect_telemetry=True)
            assert abs(d_icml - d_pruned) <= k * delta + 1e-8, (
                f"RPW_ICML vs RPW_Pruned mismatch (p={p}, k={k}): {d_icml} vs {d_pruned}"
            )
            if p == 2 and k <= 0.35:
                C_p4 = _ground_cost(A, B, 4)
                _, _, plan_p4 = RPW_Pruned(
                    n, wA, wB, C=C_p4, delta=delta, k=0.25, p=4,
                    return_plan=True, collect_telemetry=True
                )
                assert plan_p4["pruned_pct"] > 0.0, (
                    f"RPW_Pruned failed to prune infeasible edges at p=4, k=0.25 (pruned_pct={plan_p4['pruned_pct']})"
                )
            s1_val = (2.0 * p * n) / delta
            for label, d_val, plan in [("ICML", d_icml, plan_icml), ("Pruned", d_pruned, plan_pruned)]:
                row_sum = np.zeros(n, dtype=np.float64)
                col_sum = np.zeros(n, dtype=np.float64)
                if len(plan["src_idx"]) > 0:
                    np.add.at(row_sum, plan["src_idx"], plan["mass"])
                    np.add.at(col_sum, plan["dst_idx"], plan["mass"])
                    # Verify no pruned/infeasible edges leaked into the plan
                    if label == "Pruned":
                        max_edge_cost = float(np.max(C[plan["src_idx"], plan["dst_idx"]]))
                        prune_ceiling = float(s1_val) * (((plan["best_guess"] + k * delta / 4.0) / float(k)) ** p) * (float(k) ** p) + 1e-7
                        assert max_edge_cost <= prune_ceiling, (
                            f"Pruned plan leaked infeasible edge: max_cost={max_edge_cost} > ceiling={prune_ceiling}"
                        )
                    # Verify transported plan cost obeys the RPW feasibility bound
                    plan_cost = float(np.sum(plan["mass"] * C[plan["src_idx"], plan["dst_idx"]]))
                    cost_budget = ((d_val + k * delta) ** p) + 1e-6
                    assert plan_cost <= cost_budget, (
                        f"{label} plan cost {plan_cost:.6f} exceeded RPW budget {cost_budget:.6f}"
                    )
                ceil_slack = (delta / (2.0 * p * n)) + 1e-7
                assert np.all(row_sum <= wB + ceil_slack), f"{label} plan exceeded row marginal"
                assert np.all(col_sum <= wA + 1e-7), f"{label} plan exceeded col marginal"
                assert np.allclose(np.minimum(row_sum, wB) + plan["unmatched_a"], wB, atol=1e-7), f"{label} row mass not conserved"
                assert abs(np.sum(plan["mass"]) - plan["total_mass"]) <= 1e-8
                expected_mass = max(0.0, 1.0 - (d_val / float(k)))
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

        assert abs(w_bin - w_pruned) <= k * delta + 1e-6, (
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

        g_pt = float(k) * delta / 4.0
        while g_pt <= float(k):
            if abs(g_pt - w_pruned) > (0.5 * k * delta + 1e-6):
                g_scaled = (g_pt / float(k)) ** p
                s2 = (g_scaled * delta_in) / (2.0 * p)
                if s2 > 0.0:
                    solver_g = Mapping(
                        n, w, w, C_java, delta_in, float(s1), float(s2),
                        max_iters, True, p, float("inf"), float("inf"), True, False, False
                    )
                    cand_g_norm, _, _, feas_g = _eval_guess_curve(solver_g, s1, s2, 1.0, p, 1.0)
                    cand_g = (float(k) * cand_g_norm) if cand_g_norm is not None else None
                    go_left = bool(feas_g and cand_g is not None and cand_g <= g_pt + 1e-12)
                    expected_left = bool(w_pruned < g_pt)
                    assert go_left == expected_left, (
                        f"Direction invariant violated on {label} at g={g_pt:.4f} (w*={w_pruned:.4f}): "
                        f"go_left={go_left}, expected_left={expected_left}"
                    )
            g_pt += float(k) * delta / 4.0

    print("[PASS] test_rpw_bin_and_direction_invariant")


def test_lemma_2_2_k_homogeneity_and_p_monotonicity(heap="-Xmx4g"):
    """Verify Pi_{p,k}(mu, nu) == k * Pi_{p,1}(mu, nu) under truncated distance
    and power-mean monotonicity in p on normalized distances."""
    from jpype import JArray, JDouble
    faster_rpw.ensure_jvm(heap)
    n, d, delta = 35, 2, 0.05
    rng = np.random.default_rng(77)
    A = rng.uniform(0.0, 0.8, size=(n, d))
    B = rng.uniform(0.0, 0.8, size=(n, d))
    raw_dist = cdist(A, B, metric="euclidean") / np.sqrt(2.0)
    X = JArray(JDouble)([1.0 / n] * n)
    Y = JArray(JDouble)([1.0 / n] * n)

    for k in (0.35, 1.75):
        w_direct, _ = RPW_Pruned(n, X, Y, C=np.power(raw_dist, 3), delta=delta, k=k, p=3)
        trunc_dist = np.minimum(raw_dist / k, 1.0)
        w_unit, _ = RPW_Pruned(n, X, Y, C=np.power(trunc_dist, 3), delta=delta, k=1.0, p=3)
        assert abs(float(w_direct) - k * float(w_unit)) <= k * delta + 1e-6, (
            f"Lemma 2.2 violated at k={k}: direct={w_direct}, k*unit={k*w_unit}"
        )

    vals_p = [
        float(RPW_Pruned(n, X, Y, C=np.power(raw_dist, pv), delta=delta, k=1.0, p=pv)[0])
        for pv in (1, 2, 4, 8)
    ]
    for i in range(len(vals_p) - 1):
        assert vals_p[i] <= vals_p[i + 1] + delta + 1e-6
    print("[PASS] test_lemma_2_2_k_homogeneity_and_p_monotonicity")


def test_equilibrium_certificate_and_graph_metric(heap="-Xmx4g"):
    """Verify sparse plan equilibrium certificate max{k*(1-mass), w(sigma)^(1/p)}
    and non-Euclidean shortest-path graph metric parity across RPW_ICML/Pruned/Bin."""
    from jpype import JArray, JDouble
    from scipy.sparse.csgraph import shortest_path
    faster_rpw.ensure_jvm(heap)

    # 1. Sparse plan minimax equilibrium certificate
    n, p, delta, k = 32, 2, 0.05, 0.6
    rng = np.random.default_rng(55)
    A = rng.uniform(0.0, 1.0, size=(n, 2))
    B = rng.uniform(0.0, 1.0, size=(n, 2))
    B[:5] += 2.0
    C = np.power(cdist(A, B), p)
    X = JArray(JDouble)([1.0 / n] * n)
    Y = JArray(JDouble)([1.0 / n] * n)

    w_hat, _, plan = RPW_Pruned(n, X, Y, C=C, delta=delta, k=k, p=p, return_plan=True)
    src, dst, mass = plan["src_idx"], plan["dst_idx"], plan["mass"]
    assert np.all(mass > 0.0)
    plan_work = float(np.sum(mass * C[src, dst])) ** (1.0 / p)
    reject_pen = k * max(0.0, 1.0 - plan["total_mass"])
    assert abs(float(w_hat) - max(plan_work, reject_pen)) <= k * delta + 1e-3

    # 2. Non-Euclidean graph shortest-path metric parity
    total_nodes = 2 * n
    adj = np.full((total_nodes, total_nodes), np.inf, dtype=np.float64)
    np.fill_diagonal(adj, 0.0)
    for i in range(total_nodes - 1):
        w = rng.uniform(0.05, 0.25)
        adj[i, i + 1] = adj[i + 1, i] = w
    for _ in range(4 * total_nodes):
        u, v = rng.integers(0, total_nodes, size=2)
        if u != v:
            w = rng.uniform(0.05, 0.4)
            adj[u, v] = adj[v, u] = min(adj[u, v], w)
    sp = shortest_path(adj, directed=False)
    C_graph = np.power(sp[:n, n:] / np.max(sp), p)

    w_fix, _ = RPW_ICML(n, X, Y, C=C_graph, delta=delta, k=0.75, p=p)
    w_prn, _ = RPW_Pruned(n, X, Y, C=C_graph, delta=delta, k=0.75, p=p)
    w_bin, _ = RPW_Bin(n, X, Y, C=C_graph, delta=delta, k=0.75, p=p)
    assert abs(float(w_prn) - float(w_fix)) <= 1e-12
    assert abs(float(w_bin) - float(w_fix)) <= 0.75 * delta
    print("[PASS] test_equilibrium_certificate_and_graph_metric")


def run_all_invariants(heap="-Xmx4g"):
    test_identity_of_indiscernibles(heap=heap)
    test_symmetry(heap=heap)
    test_triangle_inequality(heap=heap)
    test_monotonicity_in_k_and_wasserstein_bound(heap=heap)
    test_icml_vs_pruned_parity_and_plan_marginals(heap=heap)
    test_invalid_hyperparameters(heap=heap)
    test_rpw_bin_and_direction_invariant(heap=heap)
    test_lemma_2_2_k_homogeneity_and_p_monotonicity(heap=heap)
    test_equilibrium_certificate_and_graph_metric(heap=heap)
    test_rpw_bin_tube_trapping_and_plan_certificate()
    print("ALL METRIC & ALGORITHMIC INVARIANT TESTS PASSED!")




def test_rpw_bin_tube_trapping_and_plan_certificate(heap="-Xmx4g"):
    """
    Verifies Theorem 3.5 one-sided tube-trapping guarantees and plan certificates:
      1. Adversarial oracle hitting worst-case Lemma B.1 (-delta_in/(2p)) and
         Lemma B.6 (+delta_in) slack boundaries never escapes [L, U].
      2. Near-equidistant phase-cap saturation stress instance avoids bracket escape.
      3. RPW_Bin(..., return_plan=True) produces valid marginals and minimax cost <= w_hat.
    """
    import faster_rpw.solver as solver_mod

    faster_rpw.ensure_jvm(heap)
    orig_eval = solver_mod._eval_guess_curve

    # (1) Adversarial worst-case Lemma B.1 / B.6 boundary-slack oracle
    try:
        for p in [1, 2, 4]:
            for k in [0.4, 1.5]:
                for delta in [0.05, 0.01]:
                    delta_in = 0.25 * delta
                    proj_slack = delta_in / (2.0 * p)
                    for w_true in [0.0, 0.037, 0.25, 0.5001, 0.873, 1.0]:
                        # Alternate between worst-case negative slack (Lemma B.1)
                        # and worst-case positive slack (Lemma B.6) on probes.
                        call_idx = [0]

                        def _adversarial_eval(gtSolver, s1, s2, k_pow_p, p_arg, k_arg):
                            # Recover mid from s2 = (mid^p * delta_in) / (2p)
                            mid_est = ((2.0 * p_arg * s2) / delta_in) ** (1.0 / p_arg)
                            call_idx[0] += 1
                            if mid_est < w_true:
                                # Even if solver underestimates w_true by worst-case proj_slack,
                                # tube-trapping must keep high >= w_true.
                                cand = max(0.0, w_true - proj_slack)
                            else:
                                # Even if solver overestimates mid_est by worst-case +delta_in,
                                # tube-trapping must NOT advance low > w_true.
                                cand = mid_est + delta_in
                            return cand, 0, 1.0, True

                        solver_mod._eval_guess_curve = _adversarial_eval
                        n_tiny = 4
                        X_t = np.full(n_tiny, 1.0 / n_tiny, dtype=np.float64)
                        C_t = np.zeros((n_tiny, n_tiny), dtype=np.float64)
                        w_hat, _ = RPW_Bin(n_tiny, X_t, X_t, C=C_t, delta=delta, k=k, p=p)
                        assert k * w_true - 1e-9 <= w_hat <= k * (w_true + delta) + 1e-9, (
                            f"Theorem 3.5 tube escape (p={p}, k={k}, delta={delta}, w*={w_true}): "
                            f"got {w_hat}, expected [{k*w_true}, {k*(w_true+delta)}]"
                        )
    finally:
        solver_mod._eval_guess_curve = orig_eval

    # (2) Near-equidistant phase-cap saturation stress + (3) Plan-to-scalar certificate
    rng = np.random.default_rng(777)
    n = 30
    wA = rng.dirichlet(np.ones(n) * 1.5)
    wB = rng.dirichlet(np.ones(n) * 1.5)
    D_dense = 0.25 + rng.uniform(-0.015, 0.015, size=(n, n))
    np.fill_diagonal(D_dense, 0.24)

    for p, k, delta in [(2, 0.8, 0.02), (3, 1.2, 0.02)]:
        C = np.power(D_dense, p)
        d_pruned, _ = RPW_Pruned(n, wA, wB, C=C, delta=delta, k=k, p=p)
        d_bin, _, plan = RPW_Bin(n, wA, wB, C=C, delta=delta, k=k, p=p, return_plan=True)

        assert abs(d_bin - d_pruned) <= k * delta + 1e-6, (
            f"RPW_Bin vs RPW_Pruned mismatch on dense saturation (p={p}, k={k}): {d_bin} vs {d_pruned}"
        )

        # Verify coupling marginals and minimax objective certificate
        s1_in = (2.0 * p * n) / (0.25 * delta)
        tol_m = (1.0 / s1_in) + 1e-7
        row_sum = np.zeros(n, dtype=np.float64)
        col_sum = np.zeros(n, dtype=np.float64)
        if plan["src_idx"].size > 0:
            np.add.at(row_sum, plan["src_idx"], plan["mass"])
            np.add.at(col_sum, plan["dst_idx"], plan["mass"])
            plan_cost_p = float(np.sum(plan["mass"] * C[plan["src_idx"], plan["dst_idx"]]))
            plan_wp = plan_cost_p ** (1.0 / p)
        else:
            plan_wp = 0.0

        assert np.all(row_sum <= wB + tol_m), f"RPW_Bin plan exceeded target marginals (p={p})"
        assert np.all(col_sum <= wA + tol_m), f"RPW_Bin plan exceeded source marginals (p={p})"
        unmatched_pen = k * max(0.0, 1.0 - plan["total_mass"])
        cert_obj = max(unmatched_pen, plan_wp)
        assert cert_obj <= d_bin + k * delta + 1e-5, (
            f"RPW_Bin plan objective {cert_obj} exceeded certified bound {d_bin + k * delta}"
        )

    print("[PASS] test_rpw_bin_tube_trapping_and_plan_certificate")


if __name__ == "__main__":
    run_all_invariants()
