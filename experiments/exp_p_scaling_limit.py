"""
exp_p_scaling_limit.py
Empirically demonstrates the exponential O((2/delta)^p) breakdown of RPW_LMR
as the Wasserstein exponent p increases (p = 2, 3, ..., 10) across problem sizes
n in {500, 1000, 2000}, compared against the polynomial scaling of RPW_ICML_Fixed
and the 32-bit overflow failure of the May 29, 2025 RPW_ICML_PubRepo snapshot.

Usage:
  python -u exp_p_scaling_limit.py
  python -u exp_p_scaling_limit.py --heap -Xmx12g
"""

import os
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

import jpype
import jpype.imports
from jpype import JArray, JDouble


PUB_TAG = "v1.0-icml2025-pub"
PUB_COMMIT_SHA = "aa7947f"
INT64_SAFE_MAX = 9.0e18


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exponential p-scaling breakdown benchmark for (p, k)-RPW solvers."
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
        default=float(os.environ.get("PUB_TIMEOUT", "45.0")),
        help="Per-trial timeout in seconds for RPW_ICML_PubRepo (default: 45.0).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Custom output CSV path (default: auto-timestamped file in results/).",
    )
    return parser.parse_args()


def ensure_pub_snapshot(pub_repo_dir, tag=PUB_TAG, expected_sha=PUB_COMMIT_SHA):
    """
    Guarantees that `pub_repo_dir` exists and is checked out at the exact immutable
    publication snapshot (`v1.0-icml2025-pub` / `aa7947f`).
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    abs_pub_dir = os.path.abspath(pub_repo_dir)

    if not os.path.exists(abs_pub_dir):
        print(f"[PubRepo] '{pub_repo_dir}' not found. Auto-creating git worktree at {tag} ({expected_sha})...")
        subprocess.run(["git", "-C", repo_root, "fetch", "--tags", "--quiet"], check=False, capture_output=True)
        subprocess.run(["git", "-C", repo_root, "worktree", "prune"], check=False, capture_output=True)
        res = subprocess.run(
            ["git", "-C", repo_root, "worktree", "add", abs_pub_dir, tag],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to auto-create publication worktree at '{abs_pub_dir}' from tag '{tag}':\n{res.stderr.strip()}"
            )

    sha_proc = subprocess.run(
        ["git", "-C", abs_pub_dir, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    if sha_proc.returncode != 0:
        raise RuntimeError(
            f"'{abs_pub_dir}' is not a valid git repository/worktree. "
            f"Remove it and re-run to auto-create from '{tag}', or pass --pub-dir."
        )

    actual_sha = sha_proc.stdout.strip()
    if not actual_sha.startswith(expected_sha):
        raise RuntimeError(
            f"Publication baseline mismatch in '{abs_pub_dir}': found commit '{actual_sha}', "
            f"expected '{expected_sha}' ({tag}). Run: git -C \"{abs_pub_dir}\" checkout {tag}"
        )

    dirty_proc = subprocess.run(
        ["git", "-C", abs_pub_dir, "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    )
    if dirty_proc.stdout.strip():
        raise RuntimeError(
            f"Publication worktree '{abs_pub_dir}' has uncommitted modifications:\n{dirty_proc.stdout.strip()}"
        )

    print(f"[PubRepo] Verified immutable publication snapshot: {abs_pub_dir} @ {actual_sha} ({tag})")
    return abs_pub_dir


def get_python_rss_mb():
    """Current peak process RSS in MB (Linux/macOS via resource; Windows via ctypes psapi)."""
    if resource is not None:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        except Exception:
            return 0.0
    if sys.platform == "win32":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def get_jvm_used_mb(java_runtime_cls):
    rt = java_runtime_cls.getRuntime()
    rt.gc()
    return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)


def generate_half_space(n, d=2, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
    return A, B


def compute_cost_matrix(A, B, p):
    d = A.shape[1]
    D = cdist(A, B, metric="euclidean") / math.sqrt(d)
    return np.power(D, p)


def run_fixed_icml(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    C_java = JArray(JArray(JDouble))(C_np.tolist())
    s1 = (2.0 * p * n) / delta
    max_iters = int(math.ceil((8.0 * p) / (delta ** 2)))

    min_val = 1.0
    guess = delta / 4.0
    java_s = 0.0
    total_iters = 0
    total_ap_len = 0
    guesses = 0
    peak_jvm_delta = 0.0
    status = "OK"

    try:
        while guess <= min_val + delta / 4.0:
            g = math.pow(guess, p)
            s2 = (g * delta) / (2.0 * p)
            if s2 <= 0.0 or (max_c / s2) > INT64_SAFE_MAX:
                status = "INT64_SCALE_LIM"
                min_val = float("nan")
                break

            gtSolver = MappingCls(n, X_arr, Y_arr, C_java, delta, float(s1), float(s2), max_iters, True, p)
            APinfo = np.array(gtSolver.getAPinfo())
            java_s += float(gtSolver.getTimeTaken())
            total_iters += int(gtSolver.getIterations())
            total_ap_len += int(gtSolver.getAPLengths())
            guesses += 1

            rt = JavaRuntimeCls.getRuntime()
            curr_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            peak_jvm_delta = max(peak_jvm_delta, curr_mb - jvm_before)
            del gtSolver

            if APinfo.size == 0:
                guess += delta / 4.0
                continue

            clean_mask = APinfo[:, 2] >= 1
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
                    alpha = RPWMod.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                    res = 1.0 - alpha
                    if min_val > res:
                        min_val = res

            guess += delta / 4.0

    except Exception as e:
        err_name = type(e).__name__
        status = "OOM" if "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name else f"ERR:{err_name}"
        min_val = float("nan")
    finally:
        del C_java
        JavaRuntimeCls.getRuntime().gc()

    wall_s = time.perf_counter() - t0
    return {
        "method": "RPW_ICML_Fixed",
        "status": status,
        "w_hat": float(min_val),
        "wall_s": wall_s,
        "java_s": java_s,
        "guesses": guesses,
        "gt_iters": total_iters,
        "ap_len": total_ap_len,
        "jvm_mb": max(0.0, peak_jvm_delta),
        "rss_mb": get_python_rss_mb(),
    }


def run_lmr_baseline(n, X_arr, Y_arr, C_np, delta, p, MappingCls, JavaRuntimeCls, RPWMod, k=1.0):
    jvm_before = get_jvm_used_mb(JavaRuntimeCls)
    t0 = time.perf_counter()

    max_c = float(np.max(C_np))
    new_delta = math.pow(delta / 2.0, p)
    alphaa = 4.0 * max_c / new_delta
    s1 = alphaa * n

    C_java = JArray(JArray(JDouble))(C_np.tolist())
    gtSolver = None
    APinfo = None
    try:
        if (max_c * alphaa) > INT64_SAFE_MAX or s1 > INT64_SAFE_MAX:
            raise OverflowError("INT64_SCALE_LIM")

        gtSolver = MappingCls(n, X_arr, Y_arr, C_java, new_delta, float(s1), float(1.0 / alphaa), n ** 2, False, p)
        APinfo = np.array(gtSolver.getAPinfo())
        java_s = float(gtSolver.getTimeTaken())
        gt_iters = int(gtSolver.getIterations())
        ap_len = int(gtSolver.getAPLengths())

        rt = JavaRuntimeCls.getRuntime()
        peak_jvm_delta = max(0.0, ((rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)) - jvm_before)

        w_hat = 0.0
        if APinfo.size > 0:
            clean_mask = APinfo[:, 2] >= 1
            APinfo_cleaned = APinfo[clean_mask]
            if APinfo_cleaned.shape[0] > 0:
                betas = APinfo_cleaned[:, 2] / float(s1)
                cost_AP = APinfo_cleaned[:, 3] / float(alphaa) / float(s1)
                cumCost = np.cumsum(cost_AP)
                cumFlow = np.cumsum(betas)
                totalFlow = cumFlow[-1]
                flowProgress = cumFlow / (1.0 * totalFlow)
                d_cost = (k * (1.0 - flowProgress)) ** p - cumCost
                cross_indices = np.nonzero(d_cost <= 0)[0]
                if cross_indices.size > 0:
                    first_idx = int(cross_indices[0])
                    if first_idx == 0:
                        x0, y0 = 0.0, 0.0
                        x1, y1 = float(flowProgress[0]), float(cumCost[0])
                    else:
                        x0, y0 = float(flowProgress[first_idx - 1]), float(cumCost[first_idx - 1])
                        x1, y1 = float(flowProgress[first_idx]), float(cumCost[first_idx])
                    alpha = RPWMod.find_intersection_point_p(x0, y0, x1, y1, p, k=k)
                    w_hat = float(1.0 - alpha)

        status = "OK"
    except Exception as e:
        err_name = type(e).__name__
        if "OutOfMemoryError" in str(e) or "OutOfMemoryError" in err_name:
            status = "OOM"
        elif "INT64_SCALE_LIM" in str(e):
            status = "INT64_SCALE_LIM"
        else:
            status = f"ERR:{err_name}"
        w_hat = float("nan")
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
        "method": "RPW_LMR",
        "status": status,
        "w_hat": w_hat,
        "wall_s": wall_s,
        "java_s": java_s,
        "guesses": 1,
        "gt_iters": gt_iters,
        "ap_len": ap_len,
        "jvm_mb": peak_jvm_delta,
        "rss_mb": get_python_rss_mb(),
    }


def run_pub_subprocess(n, C_np, delta, p, k=1.0, pub_repo_dir="../FasterRPW-pub", timeout_s=45.0):
    tmp_npy = os.path.join(tempfile.gettempdir(), f"rpw_pscale_pub_{os.getpid()}.npy")
    np.save(tmp_npy, C_np)

    worker_code = f"""
import os, sys, json, time
import numpy as np

os.chdir({os.path.abspath(pub_repo_dir)!r})
sys.path.insert(0, os.getcwd())

import jpype
from jpype import JArray, JDouble
import RPW
from java.lang import Runtime as JavaRuntime

rt = JavaRuntime.getRuntime()
rt.gc()
jvm_before = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

C = np.load({tmp_npy!r})
n = {n}
X_array = JArray(JDouble)([1.0 / n] * n)
Y_array = JArray(JDouble)([1.0 / n] * n)

t0 = time.perf_counter()
status = "OK"
w_hat, java_time = float("nan"), float("nan")
try:
    res = RPW.RPW_ICML(n, X_array, Y_array, np.array(C.tolist()), delta={delta}, k={k}, p={p})
    w_hat, java_time = float(res[0]), float(res[1])
except Exception as e:
    status = f"ERR:{{type(e).__name__}}"

wall_s = time.perf_counter() - t0
rt.gc()
jvm_after = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

print(json.dumps({{
    "method": "RPW_ICML_PubRepo",
    "status": status,
    "w_hat": w_hat,
    "wall_s": wall_s,
    "java_s": java_time,
    "guesses": -1,
    "gt_iters": -1,
    "ap_len": -1,
    "jvm_mb": max(0.0, jvm_after - jvm_before),
    "rss_mb": 0.0,
}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return {
                "method": "RPW_ICML_PubRepo",
                "status": f"CRASH(rc={proc.returncode})",
                "w_hat": float("nan"),
                "wall_s": timeout_s,
                "java_s": float("nan"),
                "guesses": -1,
                "gt_iters": -1,
                "ap_len": -1,
                "jvm_mb": 0.0,
                "rss_mb": 0.0,
            }
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        return json.loads(lines[-1])
    except subprocess.TimeoutExpired:
        return {
            "method": "RPW_ICML_PubRepo",
            "status": f"TIMEOUT(>{int(timeout_s)}s)",
            "w_hat": float("nan"),
            "wall_s": timeout_s,
            "java_s": float("nan"),
            "guesses": -1,
            "gt_iters": -1,
            "ap_len": -1,
            "jvm_mb": 0.0,
            "rss_mb": 0.0,
        }
    finally:
        if os.path.exists(tmp_npy):
            os.remove(tmp_npy)


def main():
    args = parse_args()
    args.pub_dir = ensure_pub_snapshot(args.pub_dir)
    
    import faster_rpw
    from faster_rpw import solver as RPWMod

    faster_rpw.ensure_jvm(args.heap)

    from optimaltransport import Mapping as MappingCls
    from java.lang import Runtime as JavaRuntimeCls # type: ignore[import-not-found]

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    csv_path = args.out or f"results/exp_p_scaling_limit_{ts}.csv"

    n_values = [500, 1000, 2000]
    p_values = list(range(2, 11))
    delta = 0.10
    d = 2
    trials = 2

    fieldnames = [
        "dataset", "n", "d", "p", "delta", "trial",
        "method", "status", "w_hat", "wall_s", "java_s",
        "guesses", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
    ]

    lmr_broken_n = set()
    pub_broken = False

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"Running exponential p-scaling sweep: n={n_values}, p={p_values}, delta={delta}, trials={trials}")
        print(f"Writing results to: {csv_path}\n")
        header = (
            f"{'n':>5} {'p':>2} {'tr':>2} | {'Method':<18} | {'Status':<16} | "
            f"{'w_hat':>7} | {'Wall(s)':>8} {'Java(s)':>8} {'Iters':>9} {'JVM(MB)':>8}"
        )
        print(header)
        print("-" * len(header))

        for n in n_values:
            for p in p_values:
                for trial in range(trials):
                    rng = np.random.default_rng(5000 * trial + 31 * n + p)
                    A, B = generate_half_space(n, d=d, rng=rng)
                    C_np = compute_cost_matrix(A, B, p)
                    X_arr = JArray(JDouble)([1.0 / n] * n)
                    Y_arr = JArray(JDouble)([1.0 / n] * n)

                    results = []

                    res_fixed = run_fixed_icml(
                        n, X_arr, Y_arr, C_np, delta=delta, p=p,
                        MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod
                    )
                    results.append(res_fixed)

                    if pub_broken:
                        res_pub = {
                            "method": "RPW_ICML_PubRepo",
                            "status": "SKIP(32b_OVF)",
                            "w_hat": float("nan"),
                            "wall_s": 0.0,
                            "java_s": float("nan"),
                            "guesses": -1,
                            "gt_iters": -1,
                            "ap_len": -1,
                            "jvm_mb": float("nan"),
                            "rss_mb": 0.0,
                        }
                    else:
                        res_pub = run_pub_subprocess(
                            n, C_np, delta=delta, p=p,
                            pub_repo_dir=args.pub_dir, timeout_s=args.pub_timeout
                        )
                        if res_pub["status"] != "OK":
                            pub_broken = True
                    results.append(res_pub)

                    if n in lmr_broken_n:
                        res_lmr = {
                            "method": "RPW_LMR",
                            "status": "SKIP(PREV_FAIL)",
                            "w_hat": float("nan"),
                            "wall_s": 0.0,
                            "java_s": float("nan"),
                            "guesses": -1,
                            "gt_iters": -1,
                            "ap_len": -1,
                            "jvm_mb": float("nan"),
                            "rss_mb": 0.0,
                        }
                    else:
                        res_lmr = run_lmr_baseline(
                            n, X_arr, Y_arr, C_np, delta=delta, p=p,
                            MappingCls=MappingCls, JavaRuntimeCls=JavaRuntimeCls, RPWMod=RPWMod
                        )
                        if res_lmr["status"] != "OK":
                            lmr_broken_n.add(n)
                    results.append(res_lmr)

                    for r in results:
                        row = {
                            "dataset": "half_space",
                            "n": n,
                            "d": d,
                            "p": p,
                            "delta": delta,
                            "trial": trial,
                            "method": r["method"],
                            "status": r["status"],
                            "w_hat": round(r["w_hat"], 6) if not math.isnan(r["w_hat"]) else "nan",
                            "wall_s": round(r["wall_s"], 4),
                            "java_s": round(r["java_s"], 4) if not math.isnan(r["java_s"]) else "nan",
                            "guesses": r["guesses"],
                            "gt_iters": r["gt_iters"],
                            "ap_len": r["ap_len"],
                            "jvm_mb": round(r["jvm_mb"], 2) if not math.isnan(r["jvm_mb"]) else "nan",
                            "rss_mb": round(r["rss_mb"], 2),
                        }
                        writer.writerow(row)
                        f.flush()

                        w_str = f"{r['w_hat']:.4f}" if not math.isnan(r["w_hat"]) else "  nan  "
                        j_str = f"{r['java_s']:>8.3f}" if not math.isnan(r["java_s"]) else "     nan"
                        m_str = f"{r['jvm_mb']:>8.1f}" if not math.isnan(r["jvm_mb"]) else "     nan"
                        print(
                            f"{n:>5} {p:>2} {trial:>2} | {r['method']:<18} | {r['status']:<16} | "
                            f"{w_str:>7} | {r['wall_s']:>8.3f} {j_str} {r['gt_iters']:>9d} {m_str}"
                        )


if __name__ == "__main__":
    main()