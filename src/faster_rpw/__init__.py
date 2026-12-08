"""
================================================================================
FILE: src/faster_rpw/__init__.py
PURPOSE:
  Public Python package initialization for faster_rpw. Exposes JVM lifecycle helpers (get_jar_path, ensure_jvm) and re-exports solver routines.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/optimaltransport.jar
  - src/faster_rpw/solver.py
  - src/faster_rpw/utils.py

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/benchmark_icml_repro.py
  - experiments/benchmark_extended_suites.py
  - experiments/exp_p_scaling_limit.py
  - experiments/exp_dimension_scaling.py
  - experiments/exp_large_n_scaling.py
- experiments/exp_external_baselines.py
  - experiments/runner.py
  - experiments/_template_experiment.py
  - tests/test_and_audit.py
  - tests/test_rpw_stress_and_falsification.py
  - tests/_template_test.py

  - experiments/exp_bin_scaling.py

  - tests/test_rpw_invariants.py

ENTRY POINT / MAIN API:
  ensure_jvm(heap: str = "-Xmx4g") -> Starts JPype JVM with optimaltransport.jar on the classpath; get_jar_path() -> Returns path to packaged JAR.
================================================================================

NOTES / ORIGINAL DOCSTRING:
faster_rpw: 64-bit scalable solver for (p, k)-Relative Partial Wasserstein (RPW).
"""

import glob
import os
import sys
from importlib.resources import files
import jpype
import jpype.imports

__version__ = "1.1.0"


def get_jar_path() -> str:
    """Returns the absolute filesystem path to the bundled 64-bit optimaltransport.jar."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "optimaltransport.jar"))

def _resolve_jvm_path() -> str | None:
    """Finds jvm.dll / libjvm.so / libjli.dylib via JPype, JAVA_HOME, or standard install paths."""
    try:
        return jpype.getDefaultJVMPath()
    except Exception:
        pass

    if sys.platform == "win32":
        patterns = [
            r"C:\Program Files\Java\*\bin\server\jvm.dll",
            r"C:\Program Files\Eclipse Adoptium\*\bin\server\jvm.dll",
            r"C:\Program Files\Microsoft\*\bin\server\jvm.dll",
            r"C:\Program Files\Amazon Corretto\*\bin\server\jvm.dll",
            r"C:\Program Files\Zulu\*\bin\server\jvm.dll",
        ]
        for pat in patterns:
            matches = sorted(glob.glob(pat), reverse=True)
            if matches:
                return matches[0]
    return None


def ensure_jvm(heap: str | None = None) -> None:
    """Starts the JPype JVM with the bundled optimaltransport.jar if not already running."""
    jar_path = get_jar_path()
    if not jpype.isJVMStarted():
        heap_flag = heap or os.environ.get("JVM_HEAP", "-Xmx12g")
        jvm_path = _resolve_jvm_path()
        if jvm_path:
            jpype.startJVM(jvm_path, heap_flag, classpath=[jar_path])
        else:
            jpype.startJVM(heap_flag, classpath=[jar_path])
    else:
        jpype.addClassPath(jar_path)


# Submodule exports MUST sit below helper definitions to avoid circular imports
from . import solver, utils  # noqa: E402
from .solver import RPW_ICML, RPW_Pruned, RPW_Bin, RPW_LMR, find_intersection_point_p  # noqa: E402
from .utils import *  # noqa: F401, F403, E402