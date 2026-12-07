"""
================================================================================
FILE: experiments/_template_experiment.py
PURPOSE:
  Canonical boilerplate template for new benchmark/experiment scripts. Implements the required SUITES registry, CLI flags (--suite, --list-suites, --heap, --out), JVM initialization, and 19-column row-flushed CSV logging.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/_exp_utils.py

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> Parses CLI args (--suite, --list-suites, --heap, --out) and executes selected suites in SUITES, writing results to CSV.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/_template_experiment.py
Copy to experiments/exp_<topic>.py when creating a new benchmark suite.
Note: Leading underscore keeps pytest and auto-discovery scripts from treating this template as a live suite.

Usage:
  python -u experiments/exp_<topic>.py --list-suites
  python -u experiments/exp_<topic>.py --suite default --heap=-Xmx12g

POST-CREATION DOCUMENTATION & LISTENER CHECKLIST:
  1. Bidirectional Headers: Add this file to REFERENCED BY in every upstream file listed in INTERNAL DEPENDENCIES.
  2. Paired Runners: Create experiments/jobs/local_<num>_<topic>.sh and arc_<num>_<topic>.sbatch; register in submit_all_arc.sh.
  3. Smoke Listener: Register a fast smoke suite in tests/test_experiments_smoke.py and run python -u tests/test_experiments_smoke.py.
  4. Dependencies: Add any new packages (e.g., POT>=0.9.0) to pyproject.toml.
  5. Web Portal: Add/update the corresponding entry in web/portalContent.json.
"""

import os
from experiments._exp_utils import get_python_rss_mb, resolve_suite_names as _resolve_suites
import sys
import csv
import math
import time
import ctypes
import argparse
from datetime import datetime

try:
    import resource
except ImportError:
    resource = None

import numpy as np
from scipy.spatial.distance import cdist
import jpype
from jpype import JArray, JDouble

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod

# ==============================================================================
# 1. MANDATORY MODULE-LEVEL SUITE REGISTRY
# ==============================================================================
SUITES = {
    "SuiteTemplate_Default": {
        "aliases": ["default", "t1"],
        "description": "Baseline template suite on uniform [0,1]^2 (n=100, p=2)",
        "dataset": "uniform",
        "n_values": [100],
        "p_values": [2],
        "d_values": [2],
        "delta": 0.10,
        "trials": 1,
        "solvers": ["RPW_Pruned", "RPW_ICML_Fixed"],
    },
}

CSV_FIELDNAMES = [
    "suite", "dataset", "n", "d", "p", "delta", "trial",
    "method", "status", "w_hat", "wall_s", "java_s",
    "guesses", "bigint_guesses", "pruned_pct", "gt_iters", "ap_len", "jvm_mb", "rss_mb",
]


def resolve_suite_names(requested):
    return _resolve_suites(SUITES, requested)


def parse_args():
    parser = argparse.ArgumentParser(description="Standardized FasterRPWExpanded experiment runner.")
    parser.add_argument("--suite", nargs="+", default=None, help="Suite name(s), aliases, or 'all'.")
    parser.add_argument("--list-suites", action="store_true", help="List available suites and exit.")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx12g"), help="JVM max heap size flag.")
    parser.add_argument("--out", default=None, help="Custom output CSV path (default: results/<script>_<suite>_<ts>.csv).")
    return parser.parse_args()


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


def generate_points(dataset, n, d, rng):
    if dataset == "uniform":
        return rng.uniform(0.0, 1.0, size=(n, d)), rng.uniform(0.0, 1.0, size=(n, d))
    if dataset == "half_space":
        A = np.column_stack([rng.uniform(0.0, 0.5, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
        B = np.column_stack([rng.uniform(0.5, 1.0, size=n), rng.uniform(0.0, 1.0, size=(n, d - 1))])
        return A, B
    raise ValueError(f"Unknown dataset '{dataset}'")


def run_suite(suite_name, args, MappingCls, JavaRuntimeCls, RPWMod):
    cfg = SUITES[suite_name]
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M")
    script_stem = os.path.splitext(os.path.basename(__file__))[0]
    csv_path = args.out or f"results/{script_stem}_{suite_name}_{ts}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for n in cfg["n_values"]:
            for d in cfg["d_values"]:
                for p in cfg["p_values"]:
                    for trial in range(cfg["trials"]):
                        rng = np.random.default_rng(5000 * trial + 31 * n + 7 * d + p)
                        A, B = generate_points(cfg["dataset"], n, d, rng)
                        C_np = np.power(cdist(A, B, metric="euclidean") / math.sqrt(d), p)
                        X_arr = JArray(JDouble)([1.0 / n] * n)
                        Y_arr = JArray(JDouble)([1.0 / n] * n)

                        for method in cfg["solvers"]:
                            t0 = time.perf_counter()
                            enable_pruning = method == "RPW_Pruned"
                            w_hat, java_s = RPWMod.RPW_ICML(
                                n, X_arr, Y_arr, C_np,
                                delta=cfg["delta"], p=p, enable_pruning=enable_pruning,
                            )
                            wall_s = time.perf_counter() - t0
                            rt = JavaRuntimeCls.getRuntime()
                            jvm_mb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

                            writer.writerow({
                                "suite": suite_name,
                                "dataset": cfg["dataset"],
                                "n": n,
                                "d": d,
                                "p": p,
                                "delta": cfg["delta"],
                                "trial": trial,
                                "method": method,
                                "status": "OK",
                                "w_hat": round(float(w_hat), 6),
                                "wall_s": round(wall_s, 4),
                                "java_s": round(float(java_s), 4),
                                "guesses": -1,
                                "bigint_guesses": -1,
                                "pruned_pct": 0.0,
                                "gt_iters": -1,
                                "ap_len": -1,
                                "jvm_mb": round(jvm_mb, 2),
                                "rss_mb": round(get_python_rss_mb(), 2),
                            })
                            f.flush()


def main():
    args = parse_args()
    if args.list_suites:
        print("Available suites:")
        for canonical, cfg in SUITES.items():
            aliases = ", ".join(cfg.get("aliases", []))
            print(f"  - {canonical:<28} | aliases: {aliases}")
            print(f"      {cfg.get('description', '')}")
        return

    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    for suite_name in resolve_suite_names(args.suite):
        run_suite(suite_name, args, MappingCls, JavaRuntimeCls, RPWMod)


if __name__ == "__main__":
    main()
