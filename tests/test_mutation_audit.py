import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOLVER_PATH = ROOT / "src" / "faster_rpw" / "solver.py"
INVARIANT_TEST = ROOT / "tests" / "test_rpw_invariants.py"

MUTANTS = [
    (
        "A1_Infeasible_Marginal_Overflow",
        "    masses = flow_mat[nz_i, nz_j].astype(np.float64)",
        "    masses = flow_mat[nz_i, nz_j].astype(np.float64)\n    if len(masses) > 0:\n        masses[0] += 0.25",
    ),
    (
        "A2_Infeasible_Pruned_Edge_Leak",
        '        max_allowed = min(global_max_cost, float(nz) * g) if enable_pruning else float("inf")',
        '        max_allowed = float("inf")',
    ),
    (
        "A3_Infeasible_OverBudget_Mass",
        "            d_cost = (k * (1.0 - cumFlow)) ** p - cumCost",
        "            d_cost = (k * (1.0 - cumFlow)) ** p - (0.05 * cumCost)",
    ),
    (
        "A4_Infeasible_Pruning_Bypassed",
        "        pruned_cnt = int(gtSolver.getPrunedCount())",
        "        pruned_cnt = 0",
    ),
    (
        "B1_Feasible_Mass_Rejected_Early",
        "        if estimate >= cumCost[-1] - 1e-15:",
        "        if False:",
    ),
    (
        "B2_Feasible_Edges_Dropped",
        "    masses = flow_mat[nz_i, nz_j].astype(np.float64)",
        "    masses = flow_mat[nz_i, nz_j].astype(np.float64) * 0.5",
    ),
    (
        "B3_Feasible_Inverted_K_Penalty",
        "        g = math.pow(guess / float(k), p)",
        "        g = math.pow(guess * float(k), p)",
    ),
    (
        "B4_Asymmetric_Cost_Distortion",
        "    C_java = _to_java_2d_double(C_norm)",
        "    C_norm = C_norm.copy()\n    C_norm[::2, :] *= 20.0\n    C_java = _to_java_2d_double(C_norm)",
    ),
]


def run_mutation_audit():
    orig_solver = SOLVER_PATH.read_text(encoding="utf-8")
    killed = []
    survived = []

    try:
        for name, target, replacement in MUTANTS:
            assert target in orig_solver, f"Mutation target missing for {name}: {target!r}"
            mut_code = orig_solver.replace(target, replacement, 1)
            SOLVER_PATH.write_text(mut_code, encoding="utf-8", newline="\n")

            res = subprocess.run(
                [sys.executable, "-u", str(INVARIANT_TEST)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            if res.returncode != 0:
                err_lines = [ln for ln in res.stderr.splitlines() if ln.strip()]
                last_line = err_lines[-1] if err_lines else "non-zero exit"
                print(f"[KILLED]   {name:<34} -> {last_line}")
                killed.append(name)
            else:
                print(f"[SURVIVED] {name:<34} -> NOT CAUGHT")
                survived.append(name)
    finally:
        SOLVER_PATH.write_text(orig_solver, encoding="utf-8", newline="\n")

    print(f"\nMutation Score: {len(killed)}/{len(MUTANTS)} mutants killed.")
    assert not survived, f"Surviving mutants detected: {survived}"


if __name__ == "__main__":
    run_mutation_audit()
