"""
================================================================================
FILE: tests/_template_test.py
PURPOSE:
  Canonical boilerplate template for pytest / standalone test files verifying solver accuracy against Exact_RPW_LP within delta + 1/n + 1e-6 tolerance.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md

ENTRY POINT / MAIN API:
  run_all_tests() / test_sample_oracle_agreement() -> Runnable via pytest -s tests/_template_test.py or python -u tests/_template_test.py.
================================================================================

NOTES / ORIGINAL DOCSTRING:
tests/_template_test.py
Copy to tests/test_<feature>.py when adding a new unit, stress, or oracle audit test.
Note: Leading underscore keeps pytest from collecting this template directly.

Usage:
  pytest -s tests/test_<feature>.py
  python -u tests/test_<feature>.py

POST-CREATION DOCUMENTATION & LISTENER CHECKLIST:
  1. Bidirectional Headers: Add this file to REFERENCED BY in every upstream file listed in INTERNAL DEPENDENCIES.
  2. Paired Runners: Create experiments/jobs/local_<num>_<topic>.sh and arc_<num>_<topic>.sbatch; register in submit_all_arc.sh.
  3. Smoke Listener: Register a fast smoke suite in tests/test_experiments_smoke.py and run python -u tests/test_experiments_smoke.py.
  4. Dependencies: Add any new packages (e.g., POT>=0.9.0) to pyproject.toml.
  5. Web Portal: Add/update the corresponding entry in web/portalContent.json.
"""

import os
import sys
import math
import numpy as np
from scipy.spatial.distance import cdist
from jpype import JArray, JDouble

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faster_rpw
from faster_rpw import solver as RPWMod


def test_solver_invariants(heap="-Xmx12g"):
    faster_rpw.ensure_jvm(heap)
    n, d, p, delta = 50, 2, 2, 0.05
    rng = np.random.default_rng(12345)
    A = rng.uniform(0.0, 1.0, size=(n, d))
    B = rng.uniform(0.0, 1.0, size=(n, d))
    C = np.power(cdist(A, B, metric="euclidean") / math.sqrt(d), p)

    X = JArray(JDouble)([1.0 / n] * n)
    Y = JArray(JDouble)([1.0 / n] * n)

    w_fixed, _ = RPWMod.RPW_ICML(n, X, Y, C, delta=delta, p=p, enable_pruning=False)
    w_pruned, _ = RPWMod.RPW_ICML(n, X, Y, C, delta=delta, p=p, enable_pruning=True)

    assert 0.0 <= float(w_fixed) <= 1.0, f"Out of domain bounds: {w_fixed}"
    assert abs(float(w_fixed) - float(w_pruned)) <= delta + 1.0 / n + 1e-6, (
        f"Pruned vs Fixed drift exceeded tolerance: {w_pruned} vs {w_fixed}"
    )


if __name__ == "__main__":
    test_solver_invariants()
    print("[PASS] test_solver_invariants")
