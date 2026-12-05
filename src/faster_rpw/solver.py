import math
import numpy as np
import jpype
import jpype.imports
from jpype import JArray, JDouble
from . import ensure_jvm
from jpype.types import *
from jpype import JArray, JDouble, JInt
from scipy.optimize import brentq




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
    new_delta = math.pow(delta / 2, p)

    nz = batch_size
    alphaa = 4.0 * np.max(C) / new_delta
    s1 = alphaa * nz

    C_java = _to_java_2d_double(C)
    gtSolver = Mapping(nz, X_array, Y_array, C_java, new_delta, float(s1), float(1 / alphaa), nz ** 2, False, p)
    APinfo = np.array(gtSolver.getAPinfo())

    if APinfo.size == 0:
        return 0, gtSolver.getTimeTaken()

    clean_mask = (APinfo[:, 2] >= 1)
    APinfo_cleaned = APinfo[clean_mask]
    if APinfo_cleaned.shape[0] == 0:
        return 0, gtSolver.getTimeTaken()

    betas = APinfo_cleaned[:, 2] / float(s1)
    cost_AP = APinfo_cleaned[:, 3] / float(alphaa) / float(s1)
    cumCost = np.cumsum(cost_AP)

    cumFlow = np.cumsum(betas)
    totalFlow = cumFlow[-1]
    flowProgress = cumFlow / (1.0 * totalFlow)

    d_cost = (k * (1 - flowProgress)) ** p - cumCost
    cross_indices = np.nonzero(d_cost <= 0)[0]
    if cross_indices.size == 0:
        return 0, gtSolver.getTimeTaken()

    first_idx = int(cross_indices[0])
    if first_idx == 0:
        x0, y0 = 0.0, 0.0
        x1, y1 = float(flowProgress[0]), float(cumCost[0])
    else:
        x0, y0 = float(flowProgress[first_idx - 1]), float(cumCost[first_idx - 1])
        x1, y1 = float(flowProgress[first_idx]), float(cumCost[first_idx])

    alpha = find_intersection_point_p(x0, y0, x1, y1, p, k=k)
    res = 1 - alpha
    return res, gtSolver.getTimeTaken()


def RPW_ICML(batch_size, X_array, Y_array, C=None, delta=0.001, k=1, p=2):
    """
    Exact implementation of the (p, k)-RPW additive approximation algorithm
    from Section 4.2 of Lahn, Raghvendra, Saarinen, & Shirzadian (ICML 2025).
    """
    ensure_jvm()
    Mapping = jpype.JClass("optimaltransport.Mapping")
    nz = batch_size
    s1 = (2.0 * p * nz) / delta
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    C_java = _to_java_2d_double(C)

    min_val = 1.0
    guess = delta / 4.0
    java_time = 0.0

    while guess <= min_val + delta / 4.0:
        g = math.pow(guess, p)
        s2 = (g * delta) / (2.0 * p)
        if s2 <= 0.0:
            guess += delta / 4.0
            continue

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
        cost_AP = APinfo_cleaned[:, 3] * float(s2) / float(s1)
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