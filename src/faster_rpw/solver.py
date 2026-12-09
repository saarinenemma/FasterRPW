"""
================================================================================
FILE: src/faster_rpw/solver.py
PURPOSE:
  Python wrapper and reference baselines around the Java Mapping solver. Provides
  RPW_ICML (with optional lazy cost pruning and optional transport plan extraction
  via return_plan=True), RPW_Pruned, RPW_Bin, RPW_LMR, centralized telemetry
  (get_last_telemetry, get_pruning_telemetry), and cooperative timeout guards
  (solve_with_timeout).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/optimaltransport/Mapping.java

REFERENCED BY (Internal files that import/call/reference this file):
  - src/faster_rpw/__init__.py
  - experiments/benchmark_icml_repro.py
  - experiments/benchmark_extended_suites.py
  - experiments/exp_p_scaling_limit.py
  - experiments/exp_dimension_scaling.py
  - experiments/exp_large_n_scaling.py
  - experiments/exp_external_baselines.py
  - experiments/plot_transport_visuals.py
  - experiments/runner.py
  - experiments/_template_experiment.py
  - experiments/exp_bin_scaling.py
  - tests/test_and_audit.py
  - tests/test_rpw_stress_and_falsification.py
  - tests/test_rpw_invariants.py
  - tests/_template_test.py

ENTRY POINT / MAIN API:
  RPW_ICML(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2, return_plan=False, collect_telemetry=False)
  RPW_Pruned(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2, return_plan=False, collect_telemetry=False)
  RPW_Bin(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2, enable_pruning=True, return_plan=False, collect_telemetry=False)
  get_last_telemetry() -> dict with guesses, bigint_guesses, pruned_pct, gt_iters, ap_len;
  get_pruning_telemetry(C, delta=0.001, k=1, p=2, guess=None) -> dict with exact pruned_count and pruned_pct;
  solve_with_timeout(fn, timeout_s, *args, **kwargs) -> executes solver with daemon timeout guard.
================================================================================
"""

import math
import threading
import numpy as np
import jpype
import jpype.imports
from jpype import JArray, JDouble
from scipy.optimize import brentq
from . import ensure_jvm

# IEEE-754 float64 preserves exact integers up to 2^53 (~9.007e15),
# safely below signed 64-bit Long.MAX_VALUE (~9.22e18) in Mapping.java.
INT64_SAFE_MAX = 9.0e15
INT32_SAFE_MAX = 2.0e9

LAST_TELEMETRY = {
    "guesses": 0,
    "bigint_guesses": 0,
    "pruned_pct": 0.0,
    "gt_iters": 0,
    "ap_len": 0,
}


def get_last_telemetry():
    """Return a copy of solver telemetry recorded during the most recent RPW solve."""
    return dict(LAST_TELEMETRY)


def get_pruning_telemetry(C, delta=0.001, k=1.0, p=2, guess=None):
    """
    On-demand helper (analogous to return_plan=True) that computes exact edge
    pruning counts and percentages without adding O(n^2) scans to the solver hot path.
    Uses the discrete unit-mass quantum 1/s1 = delta / (2pn) so cutoffs are
    lossless for arbitrary non-uniform weights.
    If guess is None, evaluates the global pruning cutoff s1 * ((1 + delta/4) / k)^p.
    """
    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.ndim != 2 or C_arr.shape[0] != C_arr.shape[1]:
        raise ValueError(f"Expected square cost matrix C, got shape {C_arr.shape}")
    nz = C_arr.shape[0]
    if nz == 0:
        return {"pruned_count": 0, "total_edges": 0, "pruned_pct": 0.0, "max_allowed_cost": 0.0}

    s1 = (2.0 * p * nz) / float(delta)
    k_pow_p = float(k) ** int(p)
    C_norm = (C_arr / k_pow_p) if k != 1.0 else C_arr
    global_max_cost = float(s1) * math.pow(1.0 + float(delta) / 4.0, p)
    if guess is None:
        max_allowed = global_max_cost
    else:
        g = math.pow(float(guess) / float(k), p)
        max_allowed = min(global_max_cost, float(s1) * g)

    pruned_count = int(np.count_nonzero(C_norm > max_allowed))
    total_edges = int(nz * nz)
    pruned_pct = 100.0 * pruned_count / float(total_edges)
    return {
        "pruned_count": pruned_count,
        "total_edges": total_edges,
        "pruned_pct": round(pruned_pct, 2),
        "max_allowed_cost": float(max_allowed),
    }


def solve_with_timeout(fn, timeout_s, *args, **kwargs):
    """
    Run a solver callable in a daemon worker thread with a wall-clock timeout.
    Raises TimeoutError if timeout_s elapses before completion.
    """
    if timeout_s is None or timeout_s <= 0:
        return fn(*args, **kwargs)
    box = {}
    err = {}

    def _worker():
        try:
            box["res"] = fn(*args, **kwargs)
        except BaseException as exc:
            err["exc"] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=float(timeout_s))
    if t.is_alive():
        raise TimeoutError(f"Solver exceeded timeout of {timeout_s:.1f}s")
    if "exc" in err:
        raise err["exc"]
    return box["res"]


def _to_java_2d_double(C):
    """Convert a NumPy array or nested list to JDouble[][] once to avoid per-guess marshaling."""
    if isinstance(C, np.ndarray):
        return JArray(JArray(JDouble))(C.tolist())
    if isinstance(C, list):
        return JArray(JArray(JDouble))(C)
    return C


def _extract_ap_curves(gtSolver, s1, s2, k_pow_p):
    """
    Extracts (cumFlow, cumCost) from either primitive long APinfo (fast path)
    or double[][] APinfoDouble (when Mapping automatically fell back to BigInteger).
    """
    if gtSolver.isUsedBigInt():
        ap_raw = np.array(gtSolver.getAPinfoDouble(), dtype=np.float64)
        if ap_raw.size == 0:
            return None, None
        clean_mask = ap_raw[:, 2] >= 1.0
        ap_clean = ap_raw[clean_mask]
        if ap_clean.shape[0] == 0:
            return None, None
        betas = ap_clean[:, 2] / float(s1)
        cost_AP = ap_clean[:, 3] * float(k_pow_p)
        return np.cumsum(betas), np.cumsum(cost_AP)
    else:
        ap_raw = np.array(gtSolver.getAPinfo())
        if ap_raw.size == 0:
            return None, None
        clean_mask = ap_raw[:, 2] >= 1
        ap_clean = ap_raw[clean_mask]
        if ap_clean.shape[0] == 0:
            return None, None
        betas = ap_clean[:, 2] / float(s1)
        cost_AP = ap_clean[:, 3] * float(s2 * k_pow_p) / float(s1)
        return np.cumsum(betas), np.cumsum(cost_AP)


def _extract_sparse_plan(flow_mat, X_arr, Y_arr, pruned_pct, best_guess):
    """
    Extract sparse positive transport edges (src_idx, dst_idx, mass) directly from
    the exact combinatorial Gabow-Tarjan augmenting-path flow matrix replayed up to
    the RPW intersection step (indexed [supply_i][demand_j]).
    """
    nz_i, nz_j = np.nonzero(flow_mat > 1e-12)
    if nz_i.size == 0:
        return {
            "src_idx": np.empty(0, dtype=np.int32),
            "dst_idx": np.empty(0, dtype=np.int32),
            "mass": np.empty(0, dtype=np.float64),
            "total_mass": 0.0,
            "unmatched_a": np.asarray(X_arr, dtype=np.float64).copy(),
            "unmatched_b": np.asarray(Y_arr, dtype=np.float64).copy(),
            "pruned_pct": float(pruned_pct),
            "best_guess": float(best_guess),
        }

    masses = flow_mat[nz_i, nz_j].astype(np.float64)
    matched_a = np.bincount(nz_i, weights=masses, minlength=len(X_arr))
    matched_b = np.bincount(nz_j, weights=masses, minlength=len(Y_arr))
    unmatched_a = np.maximum(0.0, np.asarray(Y_arr, dtype=np.float64) - matched_a)
    unmatched_b = np.maximum(0.0, np.asarray(X_arr, dtype=np.float64) - matched_b)

    return {
        "src_idx": nz_i.astype(np.int32),
        "dst_idx": nz_j.astype(np.int32),
        "mass": masses,
        "total_mass": float(np.sum(masses)),
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "pruned_pct": float(pruned_pct),
        "best_guess": float(best_guess),
    }


def _solve_icml_core(
    batch_size,
    X_array,
    Y_array,
    C=None,
    delta=0.001,
    k=1,
    p=2,
    enable_pruning=False,
    return_plan=False,
    collect_telemetry=False,
):
    if k <= 0.0:
        raise ValueError(f"k must be > 0, got {k}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    ensure_jvm()
    Mapping = jpype.JClass("optimaltransport.Mapping")
    nz = batch_size
    s1 = (2.0 * p * nz) / delta
    if s1 > INT32_SAFE_MAX:
        raise OverflowError(
            f"RPW_ICML supply scaling s1={s1:.3e} exceeds 32-bit int range in Mapping.java"
        )

    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    C_arr = np.asarray(C, dtype=np.float64)
    k_pow_p = float(k) ** int(p)
    C_norm = (C_arr / k_pow_p) if k != 1.0 else C_arr
    C_java = _to_java_2d_double(C_norm)

    # For unpruned variants, compute global max edge cost once outside the guess loop
    # so BigInteger switching is an O(1) check per guess without scanning C.
    unpruned_max_edge = (
        float(np.max(C_norm)) if (not enable_pruning and C_norm.size > 0) else 0.0
    )

    # Single discrete mass quantum is 1/s1; an edge with C_norm[a][b] > s1 * ((1 + delta/4)/k)^p
    # cannot carry even 1 quantum of flow under any valid guess.
    global_max_cost = (
        float(s1) * math.pow(1.0 + delta / 4.0, p)
        if enable_pruning
        else float("inf")
    )

    min_val = 1.0
    guess = delta / 4.0
    java_time = 0.0

    guesses = 0
    bigint_guesses = 0
    total_pruned = 0
    total_gt_iters = 0
    max_ap_len = 0

    best_solver = None
    best_step = -1
    best_frac = 1.0
    best_guess = guess
    best_pruned_pct = 0.0

    while guess <= min_val + delta / 4.0:
        g = math.pow(guess, p)
        s2 = (g * delta) / (2.0 * p)
        if s2 <= 0.0:
            raise OverflowError(
                f"RPW_ICML underflow at p={p}, k={k}, delta={delta}, guess={guess:.3e}: s2={s2:.3e}"
            )

        if enable_pruning:
            max_allowed = min(global_max_cost, float(s1) * g)
            max_edge_bound = max_allowed
        else:
            max_allowed = float("inf")
            max_edge_bound = unpruned_max_edge

        gtSolver = Mapping(
            nz,
            X_array,
            Y_array,
            C_java,
            delta,
            float(s1),
            float(s2),
            max_iters,
            True,
            p,
            float(max_allowed),
            float(max_edge_bound),
            True,
            bool(return_plan),
            bool(collect_telemetry and enable_pruning),
        )
        java_time += gtSolver.getTimeTaken()
        guesses += 1
        if gtSolver.isUsedBigInt():
            bigint_guesses += 1
        pruned_cnt = int(gtSolver.getPrunedCount()) if (collect_telemetry and enable_pruning) else 0
        total_pruned += pruned_cnt
        total_gt_iters += int(gtSolver.getIterations())
        max_ap_len = max(max_ap_len, int(gtSolver.getAPLengths()))

        cumFlow, cumCost = _extract_ap_curves(gtSolver, s1, s2, 1.0)

        if cumFlow is None:
            guess += delta / 4.0
            continue

        improved = False
        cand_step = -1
        cand_frac = 1.0
        estimate = (max(0.0, 1.0 - cumFlow[-1])) ** p
        if estimate >= cumCost[-1] - 1e-15:
            cand = 1.0 - float(cumFlow[-1])
            if min_val > cand:
                min_val = cand
                improved = True
                cand_step = int(len(cumFlow) - 1)
                cand_frac = 1.0
        else:
            d_cost = ((1.0 - cumFlow) ** p) - cumCost
            cross_indices = np.nonzero(d_cost <= 0)[0]
            if cross_indices.size > 0:
                first_idx = int(cross_indices[0])
                if first_idx == 0:
                    x0, y0 = 0.0, 0.0
                    x1, y1 = float(cumFlow[0]), float(cumCost[0])
                else:
                    x0, y0 = float(cumFlow[first_idx - 1]), float(cumCost[first_idx - 1])
                    x1, y1 = float(cumFlow[first_idx]), float(cumCost[first_idx])

                alpha = find_intersection_point_p(x0, y0, x1, y1, p, k=1.0)
                res = 1.0 - alpha
                if min_val > res:
                    min_val = res
                    improved = True
                    cand_step = first_idx
                    denom = x1 - x0
                    cand_frac = float(np.clip((alpha - x0) / denom, 0.0, 1.0)) if denom > 1e-18 else 1.0

        if improved and return_plan:
            best_solver = gtSolver
            best_step = cand_step
            best_frac = cand_frac
            best_guess = guess
            best_pruned_pct = (
                (100.0 * pruned_cnt / float(nz * nz))
                if (collect_telemetry and enable_pruning and nz > 0)
                else 0.0
            )

        guess += delta / 4.0

    avg_pruned_pct = (
        (100.0 * total_pruned / float(max(1, guesses) * nz * nz))
        if (collect_telemetry and enable_pruning and nz > 0)
        else 0.0
    )
    LAST_TELEMETRY.update({
        "guesses": guesses,
        "bigint_guesses": bigint_guesses,
        "pruned_pct": round(avg_pruned_pct, 2),
        "gt_iters": total_gt_iters,
        "ap_len": max_ap_len,
    })

    w_hat_out = float(k) * float(min_val)
    if not return_plan:
        return w_hat_out, java_time

    if best_solver is None or best_step < 0:
        best_flow_mat = np.zeros((nz, nz), dtype=np.float64)
        ap_history = []
    else:
        best_flow_mat = np.array(best_solver.getFlowAtStep(best_step, float(best_frac)), dtype=np.float64)
        raw_paths = best_solver.getAPPathsUpTo(best_step, float(best_frac))
        ap_history = [
            (float(row[0]), np.asarray(row[1:], dtype=np.int32))
            for row in raw_paths
            if len(row) >= 3 and float(row[0]) > 1e-15
        ]
    plan = _extract_sparse_plan(
        best_flow_mat,
        X_array,
        Y_array,
        pruned_pct=best_pruned_pct if best_pruned_pct > 0 else avg_pruned_pct,
        best_guess=float(k) * float(best_guess),
    )
    plan["ap_history"] = ap_history
    return w_hat_out, java_time, plan


def RPW_ICML(
    batch_size,
    X_array,
    Y_array,
    C=None,
    delta=0.001,
    k=1,
    p=2,
    return_plan=False,
    collect_telemetry=False,
):
    """
    Faithful RPW-fixed implementation of Lahn, Raghvendra, Saarinen, & Shirzadian
    (ICML 2025) on the complete bipartite graph (no edge pruning), using native
    64-bit long fast-path and O(1)-checked automatic BigInteger overflow fallback.
    """
    return _solve_icml_core(
        batch_size,
        X_array,
        Y_array,
        C=C,
        delta=delta,
        k=k,
        p=p,
        enable_pruning=False,
        return_plan=return_plan,
        collect_telemetry=collect_telemetry,
    )


def RPW_Pruned(
    batch_size,
    X_array,
    Y_array,
    C=None,
    delta=0.001,
    k=1,
    p=2,
    return_plan=False,
    collect_telemetry=False,
):
    """
    Lossless dual-feasibility edge-pruned RPW solver: lazily evaluates unit-mass
    edge cutoffs min(s1*((1+delta/4)/k)^p, s1*(guess/k)^p) on-the-fly during
    Gabow-Tarjan graph exploration with zero upfront n x n pruning scans.
    """
    return _solve_icml_core(
        batch_size,
        X_array,
        Y_array,
        C=C,
        delta=delta,
        k=k,
        p=p,
        enable_pruning=True,
        return_plan=return_plan,
        collect_telemetry=collect_telemetry,
    )


def _eval_guess_curve(gtSolver, s1, s2, k_pow_p, p, k):
    """
    Evaluate the augmenting-path equilibrium candidate at a single guess g.
    Returns (cand_w, step_idx, step_frac, is_feasible_at_guess).
    """
    cumFlow, cumCost = _extract_ap_curves(gtSolver, s1, s2, k_pow_p)
    if cumFlow is None:
        return None, -1, 1.0, False

    estimate = (k * max(0.0, 1.0 - cumFlow[-1])) ** p
    if estimate >= cumCost[-1] - 1e-15:
        cand = 1.0 - float(cumFlow[-1])
        return cand, int(len(cumFlow) - 1), 1.0, True

    d_cost = (k * (1.0 - cumFlow)) ** p - cumCost
    cross_indices = np.nonzero(d_cost <= 0)[0]
    if cross_indices.size == 0:
        return None, -1, 1.0, False

    first_idx = int(cross_indices[0])
    if first_idx == 0:
        x0, y0 = 0.0, 0.0
        x1, y1 = float(cumFlow[0]), float(cumCost[0])
    else:
        x0, y0 = float(cumFlow[first_idx - 1]), float(cumCost[first_idx - 1])
        x1, y1 = float(cumFlow[first_idx]), float(cumCost[first_idx])

    alpha = find_intersection_point_p(x0, y0, x1, y1, p, k=k)
    cand = 1.0 - float(alpha)
    denom = x1 - x0
    frac = float(np.clip((alpha - x0) / denom, 0.0, 1.0)) if denom > 1e-18 else 1.0
    return cand, first_idx, frac, True


def RPW_Bin(
    batch_size,
    X_array,
    Y_array,
    C=None,
    delta=0.001,
    k=1,
    p=2,
    enable_pruning=True,
    return_plan=False,
    collect_telemetry=False,
):
    """
    Tube-trapping bisection solver (RPW-Bin) reducing outer Gabow-Tarjan calls
    from O(1/delta) to O(log(1/delta)) using inner tolerance delta_in = delta / 2
    and lazy cumulative upper-bracket unit-mass edge pruning.
    """
    if k <= 0.0:
        raise ValueError(f"k must be > 0, got {k}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    ensure_jvm()
    Mapping = jpype.JClass("optimaltransport.Mapping")
    nz = batch_size

    delta_in = 0.25 * float(delta)
    proj_slack = delta_in / (2.0 * p)
    s1 = (2.0 * p * nz) / delta_in
    if s1 > INT32_SAFE_MAX:
        raise OverflowError(
            f"RPW_Bin supply scaling s1={s1:.3e} exceeds 32-bit int range in Mapping.java"
        )

    max_iters = int(math.ceil((8.0 * p) / (delta_in ** 2)))

    C_arr = np.asarray(C, dtype=np.float64)
    k_pow_p = float(k) ** int(p)
    C_norm = (C_arr / k_pow_p) if k != 1.0 else C_arr
    C_java = _to_java_2d_double(C_norm)

    unpruned_max_edge = (
        float(np.max(C_norm)) if (not enable_pruning and C_norm.size > 0) else 0.0
    )

    global_max_cost = (
        float(s1) * math.pow(1.0 + delta_in / 4.0, p)
        if enable_pruning
        else float("inf")
    )

    low = 0.0
    high = 1.0
    best_upper = 1.0
    java_time = 0.0

    guesses = 0
    bigint_guesses = 0
    total_pruned = 0
    total_gt_iters = 0
    max_ap_len = 0

    best_solver = None
    best_step = -1
    best_frac = 1.0
    best_guess = 1.0
    best_pruned_pct = 0.0

    while (high - low) > float(delta):
        mid = 0.5 * (low + high)
        g_mid = math.pow(mid, p)
        s2 = (g_mid * delta_in) / (2.0 * p)
        if s2 <= 0.0:
            low = mid
            continue

        if enable_pruning:
            g_high = math.pow(high, p)
            max_allowed = min(global_max_cost, float(s1) * g_high)
            max_edge_bound = max_allowed
        else:
            max_allowed = float("inf")
            max_edge_bound = unpruned_max_edge

        gtSolver = Mapping(
            nz,
            X_array,
            Y_array,
            C_java,
            delta_in,
            float(s1),
            float(s2),
            max_iters,
            True,
            p,
            float(max_allowed),
            float(max_edge_bound),
            True,
            bool(return_plan),
            bool(collect_telemetry and enable_pruning),
        )
        java_time += gtSolver.getTimeTaken()
        guesses += 1
        if gtSolver.isUsedBigInt():
            bigint_guesses += 1
        pruned_cnt = int(gtSolver.getPrunedCount()) if (collect_telemetry and enable_pruning) else 0
        total_pruned += pruned_cnt
        total_gt_iters += int(gtSolver.getIterations())
        max_ap_len = max(max_ap_len, int(gtSolver.getAPLengths()))

        cand, cand_step, cand_frac, feasible = _eval_guess_curve(
            gtSolver, s1, s2, 1.0, p, 1.0
        )

        if feasible and cand is not None and cand <= mid + delta_in + 1e-12:
            cert_upper = min(high, float(cand) + proj_slack)
            if cert_upper <= best_upper:
                best_upper = cert_upper
                if return_plan:
                    best_solver = gtSolver
                    best_step = cand_step
                    best_frac = cand_frac
                    best_guess = mid
                    best_pruned_pct = (
                        (100.0 * pruned_cnt / float(nz * nz))
                        if (collect_telemetry and enable_pruning and nz > 0)
                        else 0.0
                    )
            high = cert_upper
        else:
            low = mid

    w_hat = float(k) * float(high)
    avg_pruned_pct = (
        (100.0 * total_pruned / float(max(1, guesses) * nz * nz))
        if (collect_telemetry and enable_pruning and nz > 0)
        else 0.0
    )
    LAST_TELEMETRY.update({
        "guesses": guesses,
        "bigint_guesses": bigint_guesses,
        "pruned_pct": round(avg_pruned_pct, 2),
        "gt_iters": total_gt_iters,
        "ap_len": max_ap_len,
    })

    if not return_plan:
        return w_hat, java_time

    if best_solver is None or best_step < 0:
        best_flow_mat = np.zeros((nz, nz), dtype=np.float64)
        ap_history = []
    else:
        best_flow_mat = np.array(
            best_solver.getFlowAtStep(best_step, float(best_frac)), dtype=np.float64
        )
        raw_paths = best_solver.getAPPathsUpTo(best_step, float(best_frac))
        ap_history = [
            (float(row[0]), np.asarray(row[1:], dtype=np.int32))
            for row in raw_paths
            if len(row) >= 3 and float(row[0]) > 1e-15
        ]
    plan = _extract_sparse_plan(
        best_flow_mat,
        X_array,
        Y_array,
        pruned_pct=best_pruned_pct if best_pruned_pct > 0 else avg_pruned_pct,
        best_guess=float(k) * float(best_guess),
    )
    plan["ap_history"] = ap_history
    return w_hat, java_time, plan


def RPW_LMR(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2):
    ensure_jvm()
    Mapping = jpype.JClass("optimaltransport.Mapping")
    new_delta = math.pow(delta / 2.0, p)

    nz = batch_size
    C_arr = np.asarray(C, dtype=np.float64)
    max_c = float(np.max(C_arr)) if C_arr.size > 0 else 0.0
    alphaa = 4.0 * max_c / new_delta if max_c > 0.0 else 4.0 / new_delta
    s1 = alphaa * nz

    if s1 > INT32_SAFE_MAX:
        raise OverflowError(
            f"RPW_LMR supply scaling s1={s1:.3e} exceeds 32-bit int range in Mapping.java"
        )
    if max_c > 0.0 and (max_c * alphaa) > INT64_SAFE_MAX:
        raise OverflowError(
            f"RPW_LMR cost scaling max_c*alphaa={max_c * alphaa:.3e} exceeds safe 64-bit integer range"
        )

    C_java = _to_java_2d_double(C_arr)
    gtSolver = Mapping(
        nz,
        X_array,
        Y_array,
        C_java,
        new_delta,
        float(s1),
        float(1.0 / alphaa),
        nz ** 2,
        False,
        p,
        float("inf"),
        float(max_c),
        False,
        False,
        False,
    )
    APinfo = np.array(gtSolver.getAPinfo())

    if APinfo.size == 0:
        return 0.0, gtSolver.getTimeTaken()

    clean_mask = (APinfo[:, 2] >= 1)
    APinfo_cleaned = APinfo[clean_mask]
    if APinfo_cleaned.shape[0] == 0:
        return 0.0, gtSolver.getTimeTaken()

    betas = APinfo_cleaned[:, 2] / float(s1)
    cost_AP = APinfo_cleaned[:, 3] / float(alphaa) / float(s1)
    cumCost = np.cumsum(cost_AP)

    cumFlow = np.cumsum(betas)
    totalFlow = cumFlow[-1]
    flowProgress = cumFlow / (1.0 * totalFlow)

    d_cost = (k * (1.0 - flowProgress)) ** p - cumCost
    cross_indices = np.nonzero(d_cost <= 0)[0]
    if cross_indices.size == 0:
        return 0.0, gtSolver.getTimeTaken()

    first_idx = int(cross_indices[0])
    if first_idx == 0:
        x0, y0 = 0.0, 0.0
        x1, y1 = float(flowProgress[0]), float(cumCost[0])
    else:
        x0, y0 = float(flowProgress[first_idx - 1]), float(cumCost[first_idx - 1])
        x1, y1 = float(flowProgress[first_idx]), float(cumCost[first_idx])

    alpha = find_intersection_point_p(x0, y0, x1, y1, p, k=k)
    res = 1.0 - alpha
    return res, gtSolver.getTimeTaken()


def find_intersection_point(x1, y1, x2, y2):
    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1
    x = -b / a
    return x


def find_intersection_point_p(x0, y0, x1, y1, p, k=0.1):
    if abs(x1 - x0) <= 1e-15:
        return x1

    def f_piece(x):
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def h(x):
        return f_piece(x) - (k * (1 - x)) ** p

    return brentq(h, x0, x1)


def find_intersections(x_points, y_points, p):
    for i in range(len(x_points) - 1):
        x0, x1 = x_points[i], x_points[i + 1]
        y0, y1 = y_points[i], y_points[i + 1]

        def f_piece(x):
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

        def h(x):
            return f_piece(x) - (1 - x) ** p

        if h(x0) * h(x1) <= 0:
            try:
                root = brentq(h, x0, x1)
                return root
            except ValueError:
                continue

    return None


def find_one_intersection(x_points, y_points, p):
    for i in range(len(x_points) - 1):
        x0, x1 = x_points[i], x_points[i + 1]
        y0, y1 = y_points[i], y_points[i + 1]

        g0 = (1 - x0) ** p
        g1 = (1 - x1) ** p

        if y0 > g0 and y1 > g1:
            continue
        if y0 < g0 and y1 < g1:
            continue

        def f_piece(x):
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

        def h(x):
            return f_piece(x) - (1 - x) ** p

        return brentq(h, x0, x1)

    return None
