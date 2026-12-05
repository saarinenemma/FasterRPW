import math
import numpy as np
import jpype
import jpype.imports
from jpype import JArray, JDouble, JInt
from jpype.types import *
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
    gtSolver = Mapping(nz, X_array, Y_array, C_java, new_delta, float(s1), float(1.0 / alphaa), nz ** 2, False, p)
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


def RPW_ICML(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2):
    """
    Exact implementation of the (p, k)-RPW additive approximation algorithm
    from Section 4.2 of Lahn, Raghvendra, Saarinen, & Shirzadian (ICML 2025),
    with Appendix C (p, k) distance normalization and exact budget-clamping
    to prevent 64-bit integer overflow at arbitrary exponent p.
    """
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

    # Appendix C distance normalization: dividing C by k^p aligns GTTransport.java's
    # built-in k=1 stopping predicate ((s1 - curTransposed)/s1)^p >= (curCost * s2)/s1
    # for arbitrary k > 0 without changing discrete integer cost ratios.
    C_arr = np.asarray(C, dtype=np.float64)
    k_pow_p = float(k) ** int(p)
    C_norm = (C_arr / k_pow_p) if k != 1.0 else C_arr
    max_c_norm = float(np.max(C_norm)) if C_norm.size > 0 else 0.0

    # Pre-marshal unclamped C_java once; only re-marshal a clamped copy when
    # max_c_norm / s2 exceeds INT64_SAFE_MAX at very large p.
    C_java_unclamped = _to_java_2d_double(C_norm)

    min_val = 1.0
    guess = delta / 4.0
    java_time = 0.0

    while guess <= min_val + delta / 4.0:
        # In k-normalized coordinates, guess_norm = guess / k -> s2 = ((guess/k)^p * delta)/(2p)
        g = math.pow(guess / float(k), p)
        s2 = (g * delta) / (2.0 * p)
        if s2 <= 0.0:
            raise OverflowError(
                f"RPW_ICML underflow at p={p}, k={k}, delta={delta}, guess={guess:.3e}: s2={s2:.3e}"
            )

        # Any edge with normalized cost > g exceeds the entire candidate matching budget g
        # and can never be part of a feasible flow; clamping to g + 2*s2 preserves exact
        # feasibility while keeping discrete integer weights < INT64_SAFE_MAX.
        if max_c_norm > 0.0 and (max_c_norm / s2) > INT64_SAFE_MAX:
            cap_val = g + 2.0 * s2
            if (cap_val / s2) > INT64_SAFE_MAX:
                raise OverflowError(
                    f"RPW_ICML budget ceiling (2p/delta)={cap_val / s2:.3e} exceeds {INT64_SAFE_MAX:.1e}"
                )
            C_java = _to_java_2d_double(np.minimum(C_norm, cap_val))
        else:
            C_java = C_java_unclamped

        gtSolver = Mapping(nz, X_array, Y_array, C_java, delta, float(s1), float(s2), max_iters, True, p)
        APinfo = np.array(gtSolver.getAPinfo())
        java_time += gtSolver.getTimeTaken()

        if APinfo.size == 0:
            guess += delta / 4.0
            continue

        clean_mask = (APinfo[:, 2] >= 1)
        APinfo_cleaned = APinfo[clean_mask]
        if APinfo_cleaned.shape[0] == 0:
            guess += delta / 4.0
            continue

        betas = APinfo_cleaned[:, 2] / float(s1)
        # Rescale normalized cost back to original units (k^p * s2 / s1)
        cost_AP = APinfo_cleaned[:, 3] * float(s2 * k_pow_p) / float(s1)
        cumCost = np.cumsum(cost_AP)
        cumFlow = np.cumsum(betas)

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
