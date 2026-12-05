import math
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
        # APinfoDouble[:, 3] already holds APnetcost * (s2 / s1) computed in BigDecimal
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


def _solve_icml_core(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2, enable_pruning=False):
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

    # Global horizon pruning threshold (when enable_pruning=True):
    # No single matched pair (mass 1/n) can ever exceed the worst-case budget (1 + delta/4)^p.
    global_max_cost = (
        float(nz) * math.pow((1.0 + delta / 4.0) / float(k), p)
        if enable_pruning
        else float("inf")
    )

    min_val = 1.0
    guess = delta / 4.0
    java_time = 0.0

    while guess <= min_val + delta / 4.0:
        g = math.pow(guess / float(k), p)
        s2 = (g * delta) / (2.0 * p)
        if s2 <= 0.0:
            raise OverflowError(
                f"RPW_ICML underflow at p={p}, k={k}, delta={delta}, guess={guess:.3e}: s2={s2:.3e}"
            )

        # Per-guess feasibility pruning (when enable_pruning=True):
        # Any edge with C_norm[i,j] > n * g contributes > g cost on a single unit of flow (1/n)
        # and is excluded from the bipartite graph completely (never clamped).
        max_allowed = min(global_max_cost, float(nz) * g) if enable_pruning else float("inf")

        gtSolver = Mapping(
            nz, X_array, Y_array, C_java, delta, float(s1), float(s2),
            max_iters, True, p, float(max_allowed), True
        )
        java_time += gtSolver.getTimeTaken()
        cumFlow, cumCost = _extract_ap_curves(gtSolver, s1, s2, k_pow_p)

        if cumFlow is None:
            guess += delta / 4.0
            continue

        estimate = (k * max(0.0, 1.0 - cumFlow[-1])) ** p
        if estimate > cumCost[-1]:
            cand = 1.0 - float(cumFlow[-1])
            if min_val > cand:
                min_val = cand
        else:
            d_cost = (k * (1.0 - cumFlow)) ** p - cumCost
            cross_indices = np.nonzero(d_cost <= 0)[0]
            if cross_indices.size > 0:
                first_idx = int(cross_indices[0])
                if first_idx == 0:
                    x0, y0 = 0.0, 0.0
                    x1, y1 = float(cumFlow[0]), float(cumCost[0])
                else:
                    x0, y0 = float(cumFlow[first_idx - 1]), float(cumCost[first_idx - 1])
                    x1, y1 = float(cumFlow[first_idx]), float(cumCost[first_idx])

                alpha = find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                res = 1.0 - alpha
                if min_val > res:
                    min_val = res

        guess += delta / 4.0

    return min_val, java_time


def RPW_ICML(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2):
    """
    Faithful RPW-fixed implementation of Section 4.2 of Lahn, Raghvendra, Saarinen,
    & Shirzadian (ICML 2025) on the complete bipartite graph (no edge pruning/clamping),
    using native 64-bit long fast-path and automatic BigInteger overflow fallback.
    """
    return _solve_icml_core(batch_size, X_array, Y_array, C=C, delta=delta, k=k, p=p, enable_pruning=False)


def RPW_Pruned(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2):
    """
    Archived RPW-Pruned variant: removes globally infeasible edges (C > n*(1+delta/4)^p)
    and per-guess infeasible edges (C > n*(g/k)^p) from the bipartite graph rather
    than clamping costs.
    """
    return _solve_icml_core(batch_size, X_array, Y_array, C=C, delta=delta, k=k, p=p, enable_pruning=True)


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
    # allowBigInt=False so legacy RPW_LMR never gets retroactive arbitrary-precision handling
    gtSolver = Mapping(
        nz, X_array, Y_array, C_java, new_delta, float(s1), float(1.0 / alphaa),
        nz ** 2, False, p, float("inf"), False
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
