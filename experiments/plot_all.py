"""
================================================================================
FILE: experiments/plot_all.py
PURPOSE:
  Unified orchestrator that discovers all experiments/plot_*.py scripts, reports
  which experiment CSV datasets are present in results/, executes every plot
  script whose data is available, and gracefully skips missing datasets with
  exit code 0.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/plot_benchmark_repro.py
  - experiments/plot_dimension_scaling.py
  - experiments/plot_extended_suites.py
  - experiments/plot_external_baselines.py
  - experiments/plot_k_sensitivity.py
  - experiments/plot_large_n_scaling.py
  - experiments/plot_p_scaling_limit.py
  - experiments/plot_transport_visuals.py

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_all.py [--results-dir results] [--plots-dir results/plots] [--strict]
================================================================================
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

# Maps plot script filename -> expected CSV glob pattern(s) in results_dir
# (Empty list means standalone figure generator that does not require a CSV)
PLOT_CSV_PATTERNS = {
    "plot_benchmark_repro.py": ["benchmark_icml_repro_*.csv"],
    "plot_extended_suites.py": ["benchmark_extended_*.csv"],
    "plot_p_scaling_limit.py": ["exp_p_scaling_limit_*.csv"],
    "plot_dimension_scaling.py": ["exp_dimension_scaling_*.csv"],
    "plot_large_n_scaling.py": ["exp_large_n_*.csv"],
    "plot_k_sensitivity.py": ["exp_k_sensitivity_*.csv"],
    "plot_external_baselines.py": ["exp_external_baselines_*.csv"],
    "plot_bin_scaling.py": ["exp_bin_scaling_*.csv"],
    "plot_transport_visuals.py": [],
}


def discover_plot_scripts(exp_dir: Path):
    scripts = []
    for p in sorted(exp_dir.glob("plot_*.py")):
        if p.name in {"plot_all.py", "_template_plot.py"}:
            continue
        scripts.append(p)
    return scripts


def check_dataset_availability(script_name: str, results_dir: Path):
    patterns = PLOT_CSV_PATTERNS.get(script_name)
    if patterns is None:
        stem = script_name.replace("plot_", "").replace(".py", "")
        patterns = [f"*{stem}*.csv"]

    if len(patterns) == 0:
        return "STANDALONE", []

    matched = []
    for pat in patterns:
        matched.extend(sorted(glob.glob(str(results_dir / pat)), key=os.path.getmtime))

    if matched:
        return "FOUND", matched
    return "MISSING", []


def main():
    parser = argparse.ArgumentParser(
        description="Run all available plot scripts whose experiment CSVs exist in results/."
    )
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark CSVs.")
    parser.add_argument("--plots-dir", default="results/plots", help="Output directory for deterministic plots.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if a plot script with available data crashes.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    exp_dir = repo_root / "experiments"
    results_dir = (repo_root / args.results_dir).resolve()
    plots_dir = (repo_root / args.plots_dir).resolve()
    os.makedirs(plots_dir, exist_ok=True)

    scripts = discover_plot_scripts(exp_dir)
    print(f"Scanning {results_dir} for experiment datasets ({len(scripts)} plot scripts discovered):\n")
    print(f"{'Plot Script':<30} | {'Dataset Status':<14} | {'Matched Files'}")
    print("-" * 82)

    plan = []
    for script in scripts:
        status, files = check_dataset_availability(script.name, results_dir)
        detail = f"{len(files)} CSV(s) (latest: {Path(files[-1]).name})" if files else (
            "Synthetic / self-contained" if status == "STANDALONE" else "No matching CSV in results/"
        )
        print(f"{script.name:<30} | {status:<14} | {detail}")
        plan.append((script, status, files))

    print("\n" + "=" * 82)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    ran_ok, skipped, failed = 0, 0, 0
    for script, status, _ in plan:
        if status == "MISSING":
            print(f"[SKIP] {script.name:<28} -> missing CSV dataset (ignored)")
            skipped += 1
            continue

        cmd = [sys.executable, "-u", str(script)]
        res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[OK]   {script.name:<28} -> rendered successfully")
            ran_ok += 1
        elif "FileNotFoundError" in res.stderr:
            print(f"[SKIP] {script.name:<28} -> dataset not found at runtime (ignored)")
            skipped += 1
        else:
            print(f"[FAIL] {script.name:<28} -> exit code {res.returncode}")
            if res.stderr.strip():
                last_lines = "\n".join(res.stderr.strip().splitlines()[-6:])
                print(f"       {last_lines}")
            failed += 1

    print("=" * 82)
    print(f"Summary: {ran_ok} succeeded, {skipped} skipped (missing data), {failed} failed.")
    if args.strict and failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
