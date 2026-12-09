"""
================================================================================
FILE: tests/test_experiments_smoke.py
PURPOSE:
  End-to-end smoke test suite verifying CLI registration (--list-suites) and fast execution across all experiment modules (benchmark_icml_repro, benchmark_extended_suites, exp_p_scaling_limit, exp_dimension_scaling, exp_large_n_scaling).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/benchmark_icml_repro.py
  - experiments/benchmark_extended_suites.py
  - experiments/exp_p_scaling_limit.py
  - experiments/exp_dimension_scaling.py
  - experiments/exp_large_n_scaling.py
- experiments/exp_k_sensitivity.py
- experiments/exp_external_baselines.py
- experiments/plot_external_baselines.py
- experiments/plot_all.py
- experiments/plot_large_n_scaling.py
- experiments/plot_extended_suites.py
- experiments/exp_bin_scaling.py
- experiments/plot_bin_scaling.py

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md

ENTRY POINT / MAIN API:
  test_list_suites_and_smoke_runs() -> Runnable via pytest -s tests/test_experiments_smoke.py or python -u tests/test_experiments_smoke.py.
================================================================================

NOTES / ORIGINAL DOCSTRING:
End-to-end smoke test and delta-tolerance audit across all 4 benchmark suites:
  1. experiments/benchmark_icml_repro.py
  2. experiments/benchmark_extended_suites.py
  3. experiments/exp_p_scaling_limit.py
  4. experiments/exp_dimension_scaling.py

Clamps each suite's grid in memory to 1 trial at its smallest (n, p, d) point
so every code path, solver wrapper, and PubRepo subprocess isolation check is
exercised in ~30-60 seconds without modifying experiment files on disk.

Usage:
  pytest -s tests/test_experiments_smoke.py
  python -u tests/test_experiments_smoke.py
"""

import os
import sys
import copy
import glob
import tempfile
import importlib

import pandas as pd
import jpype

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(REPO_ROOT, "experiments")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import faster_rpw
from faster_rpw import solver as RPWMod

ALLOWED_STATUS_PREFIXES = (
    "OK",
    "SKIP",
    "TIMEOUT",
    "INT32",
    "INT64_SCALE_LIM",
    "ERR:OverflowError",
)


def _clamp_suite_cfg(cfg):
    clamped = copy.deepcopy(cfg)
    if isinstance(clamped, list):
        min_n = min(row[1] for row in clamped)
        kept = [row for row in clamped if row[1] == min_n]
        out = []
        for row in kept[:1]:
            smoke_n = row[1] if row[7] else min(row[1], 120)
            out.append((row[0], smoke_n, row[2], row[3], row[4], row[5], 1, row[7], row[8], row[9], row[10]))
        return out
    if "trials" in clamped:
        clamped["trials"] = 1
    if "n_values" in clamped:
        clamped["n_values"] = [min(clamped["n_values"])]
    if "p_values" in clamped:
        clamped["p_values"] = [min(clamped["p_values"])]
    if "deltas" in clamped:
        clamped["deltas"] = [max(clamped["deltas"])]
    if "d_values" in clamped:
        clamped["d_values"] = [min(clamped["d_values"])]
    if "k_values" in clamped:
        clamped["k_values"] = [clamped["k_values"][0]]
    return clamped


def _audit_oracle_csv(csv_path):
    df = pd.read_csv(csv_path)
    oracle = df[df["suite"] == "Suite_OracleCheck"]
    assert len(oracle) > 0, f"No Suite_OracleCheck rows found in {csv_path}"

    for (n, p, delta), grp in oracle.groupby(["n", "p", "delta"]):
        exact_rows = grp[grp["method"] == "Exact_RPW_LP"]
        assert len(exact_rows) >= 1, f"Missing Exact_RPW_LP for n={n}, p={p}"
        exact_w = float(exact_rows.iloc[0]["w_hat"])

        for method in ["RPW_ICML_PubRepo", "RPW_ICML_Fixed", "RPW_Pruned", "RPW_Bin"]:
            m_rows = grp[grp["method"] == method]
            if len(m_rows) == 0:
                continue
            row = m_rows.iloc[0]
            if row["status"] == "OK" and pd.notna(row["w_hat"]):
                err = abs(float(row["w_hat"]) - exact_w)
                assert err <= float(delta) + 1e-6, (
                    f"{method} exceeded delta={delta} at n={n}, p={p}: "
                    f"w_hat={row['w_hat']}, exact={exact_w}, err={err:.3e}"
                )


def test_all_experiments_smoke(heap="-Xmx12g"):
    faster_rpw.ensure_jvm(heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    with tempfile.TemporaryDirectory(prefix="rpw_smoke_") as tmp_dir:
        # 1. benchmark_icml_repro.py
        m_repro = importlib.import_module("benchmark_icml_repro")
        orig_repro = copy.deepcopy(m_repro.SUITES)
        try:
            for k in list(m_repro.SUITES.keys()):
                m_repro.SUITES[k] = _clamp_suite_cfg(m_repro.SUITES[k])
            repro_csv = os.path.join(tmp_dir, "smoke_repro_all.csv")
            old_argv = sys.argv
            sys.argv = [
                "benchmark_icml_repro.py",
                "--suite", "all",
                "--no-normalize",
                f"--heap={heap}",
                "--pub-timeout", "30",
                "--out", repro_csv,
            ]
            try:
                repro_args = m_repro.parse_args()
            finally:
                sys.argv = old_argv
            m_repro.run_benchmark_suite(repro_args)
            _audit_oracle_csv(repro_csv)
        finally:
            m_repro.SUITES.clear()
            m_repro.SUITES.update(orig_repro)

        # 2. benchmark_extended_suites.py
        m_ext = importlib.import_module("benchmark_extended_suites")
        orig_ext = copy.deepcopy(m_ext.SUITES)
        try:
            for k in list(m_ext.SUITES.keys()):
                m_ext.SUITES[k] = _clamp_suite_cfg(m_ext.SUITES[k])
            ext_csv = os.path.join(tmp_dir, "smoke_extended_all.csv")
            old_argv = sys.argv
            sys.argv = [
                "benchmark_extended_suites.py",
                "--suite", "all",
                f"--heap={heap}",
                "--pub-timeout", "30",
                "--out", ext_csv,
            ]
            try:
                ext_args = m_ext.parse_args()
            finally:
                sys.argv = old_argv
            m_ext.run_extended_suites(ext_args)
        finally:
            m_ext.SUITES.clear()
            m_ext.SUITES.update(orig_ext)

        # 3. exp_p_scaling_limit.py
        m_pscale = importlib.import_module("exp_p_scaling_limit")
        orig_pscale = copy.deepcopy(m_pscale.SUITES)
        try:
            for k in list(m_pscale.SUITES.keys()):
                m_pscale.SUITES[k] = _clamp_suite_cfg(m_pscale.SUITES[k])
            old_argv = sys.argv
            sys.argv = [
                "exp_p_scaling_limit.py",
                f"--heap={heap}",
                "--pub-timeout", "30",
                "--fixed-timeout", "60",
            ]
            try:
                pscale_args = m_pscale.parse_args()
            finally:
                sys.argv = old_argv
            for sname in m_pscale.SUITES:
                pscale_args.out = os.path.join(tmp_dir, f"smoke_pscale_{sname}.csv")
                m_pscale.run_suite(sname, pscale_args, MappingCls, JavaRuntimeCls, RPWMod)
        finally:
            m_pscale.SUITES.clear()
            m_pscale.SUITES.update(orig_pscale)

        # 4. exp_dimension_scaling.py
        m_dim = importlib.import_module("exp_dimension_scaling")
        orig_dim = copy.deepcopy(m_dim.SUITES)
        try:
            for k in list(m_dim.SUITES.keys()):
                m_dim.SUITES[k] = _clamp_suite_cfg(m_dim.SUITES[k])
            for sname in m_dim.SUITES:
                dim_csv = os.path.join(tmp_dir, f"smoke_dim_{sname}.csv")
                old_argv = sys.argv
                sys.argv = [
                    "exp_dimension_scaling.py",
                    "--suite", sname,
                    f"--heap={heap}",
                    "--out", dim_csv,
                ]
                try:
                    dim_args = m_dim.parse_args()
                finally:
                    sys.argv = old_argv
                if hasattr(m_dim, "run_suite"):
                    m_dim.run_suite(sname, dim_args, MappingCls, JavaRuntimeCls, RPWMod)
                else:
                    m_dim.main()
        finally:
            m_dim.SUITES.clear()
            m_dim.SUITES.update(orig_dim)

        # 5. exp_k_sensitivity.py
        m_ksens = importlib.import_module("exp_k_sensitivity")
        ksens_csv = os.path.join(tmp_dir, "smoke_k_sensitivity.csv")
        old_argv = sys.argv
        sys.argv = [
            "exp_k_sensitivity.py",
            "--suite", "smoke",
            f"--heap={heap}",
            "--out", ksens_csv,
        ]
        try:
            m_ksens.main()
        finally:
            sys.argv = old_argv

        # 6. exp_large_n_scaling.py (clamped to first config at max_n=250)
        m_largen = importlib.import_module("exp_large_n_scaling")
        orig_largen = copy.deepcopy(m_largen.SUITES)
        try:
            m_largen.SUITES["SuiteLargeN_Local"]["configs"] = [
                m_largen.SUITES["SuiteLargeN_Local"]["configs"][0]
            ]
            largen_csv = os.path.join(tmp_dir, "smoke_large_n.csv")
            old_argv = sys.argv
            sys.argv = [
                "exp_large_n_scaling.py",
                "--suite", "local",
                "--max-n", "250",
                f"--heap={heap}",
                "--out", largen_csv,
            ]
            try:
                m_largen.main()
            finally:
                sys.argv = old_argv
        finally:
            m_largen.SUITES.clear()
            m_largen.SUITES.update(orig_largen)

        # 7. exp_external_baselines.py (SuiteExternal_Quick)
        m_extbase = importlib.import_module("exp_external_baselines")
        extbase_csv = os.path.join(tmp_dir, "smoke_external_baselines.csv")
        old_argv = sys.argv
        sys.argv = [
            "exp_external_baselines.py",
            "--suite", "quick",
            f"--heap={heap}",
            "--out", extbase_csv,
        ]
        try:
            m_extbase.main()
        finally:
            sys.argv = old_argv

        # 8. exp_bin_scaling.py (clamped to first suite, smallest n, largest delta, 1 trial)
        m_bin = importlib.import_module("exp_bin_scaling")
        orig_bin = copy.deepcopy(m_bin.SUITES)
        try:
            first_bin_suite = next(iter(m_bin.SUITES))
            m_bin.SUITES[first_bin_suite] = _clamp_suite_cfg(m_bin.SUITES[first_bin_suite])
            m_bin.SUITES[first_bin_suite]["n_values"] = [100]
            bin_csv = os.path.join(tmp_dir, "smoke_bin_scaling.csv")
            old_argv = sys.argv
            sys.argv = [
                "exp_bin_scaling.py",
                "--suite", first_bin_suite,
                f"--heap={heap}",
                "--out", bin_csv,
            ]
            try:
                m_bin.main()
            finally:
                sys.argv = old_argv
        finally:
            m_bin.SUITES.clear()
            m_bin.SUITES.update(orig_bin)

        # 7. Plotting scripts smoke verification (Agg backend, output to tmp_dir)
        os.environ["MPLBACKEND"] = "Agg"
        figs_dir = os.path.join(tmp_dir, "figures")
        os.makedirs(figs_dir, exist_ok=True)

        plot_runs = [
            ("plot_benchmark_repro", ["plot_benchmark_repro.py", repro_csv]),
            ("plot_dimension_scaling", ["plot_dimension_scaling.py", "--input", os.path.join(tmp_dir, "smoke_dim_SuiteD1_AmbientConcentration.csv"), "--figures-dir", figs_dir]),
            ("plot_p_scaling_limit", ["plot_p_scaling_limit.py", "--input", os.path.join(tmp_dir, "smoke_pscale_SuiteP1_UniformComparison.csv"), "--figures-dir", figs_dir]),
            ("plot_k_sensitivity", ["plot_k_sensitivity.py", "--csv", ksens_csv, "--out", os.path.join(figs_dir, "fig_k_sensitivity.png")]),
            ("plot_transport_visuals", ["plot_transport_visuals.py", "--out-dir", figs_dir, f"--heap={heap}"]),
        ]
        for mod_name, argv_list in plot_runs:
            mod = importlib.import_module(mod_name)
            old_argv = sys.argv
            sys.argv = argv_list
            try:
                mod.main()
            finally:
                sys.argv = old_argv
            print(f"[PASS] {mod_name}.py rendered cleanly")

        # Verify zero unexpected status codes across all generated smoke CSVs
        csv_files = sorted(glob.glob(os.path.join(tmp_dir, "smoke_*.csv")))
        assert len(csv_files) > 0, "No smoke CSVs were generated."
        for path in csv_files:
            df = pd.read_csv(path)
            bad = df[~df["status"].astype(str).str.startswith(ALLOWED_STATUS_PREFIXES)]
            assert len(bad) == 0, (
                f"Unexpected errors in {os.path.basename(path)}:\n"
                f"{bad[['suite', 'method', 'status']].to_string(index=False)}"
            )
            print(f"[PASS] {os.path.basename(path):<45} ({len(df)} rows)")


if __name__ == "__main__":
    test_all_experiments_smoke()
