"""
================================================================================
FILE: experiments/_exp_utils.py
PURPOSE:
  Shared utility functions for experiment scripts in experiments/, centralizing cross-platform process RSS memory measurement and canonical suite-name / alias resolution so individual experiment files avoid duplicating OS-level boilerplate.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - None (leaf helper module using Python stdlib)

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/_template_experiment.py
  - experiments/benchmark_icml_repro.py
  - experiments/exp_dimension_scaling.py
  - experiments/exp_large_n_scaling.py
  - experiments/exp_k_sensitivity.py
  - experiments/exp_p_scaling_limit.py
- experiments/exp_external_baselines.py

  - experiments/exp_bin_scaling.py

ENTRY POINT / MAIN API:
  get_python_rss_mb() -> float (peak/current process RSS in MiB across Linux, macOS, and Windows);
  resolve_suite_names(suites_dict, requested) -> list of canonical suite keys matching aliases or "all".
================================================================================
"""

import ctypes
import os
import sys


def resolve_suite_names(suites_dict, requested):
    """Resolve CLI suite names or aliases (including "all") against a SUITES registry."""
    if not requested:
        requested = ["all"]
    alias_map = {}
    for canonical, cfg in suites_dict.items():
        alias_map[canonical.lower()] = canonical
        for al in cfg.get("aliases", []):
            alias_map[al.lower()] = canonical

    resolved = []
    for item in requested:
        key = item.strip().lower()
        if key == "all":
            for canonical in suites_dict:
                if canonical not in resolved:
                    resolved.append(canonical)
        elif key in alias_map:
            canonical = alias_map[key]
            if canonical not in resolved:
                resolved.append(canonical)
        else:
            valid = ", ".join(sorted(alias_map.keys()))
            raise ValueError(f"Unknown suite '{item}'. Valid options: all, {valid}")
    return resolved


def get_python_rss_mb():
    """Return current/peak Python process Resident Set Size (RSS) in MiB."""
    try:
        if sys.platform.startswith("win"):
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
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
        else:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                return round(rss / (1024.0 * 1024.0), 2)
            return round(rss / 1024.0, 2)
    except Exception:
        pass
    return 0.0
