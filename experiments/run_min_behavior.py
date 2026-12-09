"""
================================================================================
FILE: experiments/run_min_behavior.py
PURPOSE:
  Fast pre-sbatch behavioral verification harness across all 8 experiment modules
  and all 9 plotting scripts. Runs minimal multi-point curves (2-3 points per axis,
  1 trial) in an isolated results/min_behavior/ directory so you can verify
  numerical correctness, pruning behavior, bisection query reduction, phase
  transitions, and plot rendering in ~30-90 seconds before submitting cluster jobs.

ENTRY POINT / MAIN API:
  python -u experiments/run_min_behavior.py [--heap -Xmx4g] [--out-dir results/min_behavior]
================================================================================
"""

import argparse
import copy
import glob
import importlib
import os
import sys
import time

os.environ["MPLBACKEND"] = "Agg"

import jpype
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(REPO_ROOT, "experiments")
SRC_DIR = os.path.join(REPO_ROOT, "src")
for p in (REPO_ROOT, EXP_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import faster_rpw
from faster_rpw import solver as RPWMod


def _verify_csv_behavior(csv_path, name):
    df = pd.read_csv(csv_path)
    assert len(df) > 0, f"[{name}] Empty CSV: {csv_path}"
    bad = df[~df["status"].astype(str).str.startswith(("OK", "SKIP", "TIMEOUT", "INT32", "INT64"))]
    assert len(bad) == 0, f"[{name}] Unexpected error statuses:\n{bad[['suite', 'method', 'status']]}"

    ok = df[df["status"] == "OK"].copy()
    assert len(ok) > 0, f"[{name}] Zero OK rows in {csv_path}"

    # Check cross-solver agreement against RPW_Pruned wherever both ran
    pruned = ok[ok["method"] == "RPW_Pruned"]
    if not pruned.empty:
        group_cols = [c for c in ["suite", "dataset", "geometry", "noise_type", "n", "d", "p", "delta", "k", "eta_true", "trial"] if c in ok.columns]
        max_drift = 0.0
        for _, grp in ok.groupby(group_cols, dropna=False):
            p_rows = grp[grp["method"] == "RPW_Pruned"]
            if p_rows.empty:
                continue
            w_ref = float(p_rows.iloc[0]["w_hat"])
            delta_v = float(p_rows.iloc[0]["delta"])
            n_v = int(p_rows.iloc[0]["n"])
            tol = delta_v + (1.0 / max(1, n_v)) + 1e-4
            for _, row in grp.iterrows():
                if row["method"] in {"Approx_FixedAlpha_PW", "Sinkhorn_UOT", "Lambda_ROBOT", "RPW_ICML_PubRepo", "RPW_LMR"}:
                    continue
                if pd.notna(row["w_hat"]):
                    drift = abs(float(row["w_hat"]) - w_ref)
                    max_drift = max(max_drift, drift)
                    assert drift <= tol, (
                        f"[{name}] Solver drift exceeded tolerance ({drift:.4f} > {tol:.4f}) "
                        f"for {row['method']} vs RPW_Pruned (w={row['w_hat']}, ref={w_ref})"
                    )
    return len(df), len(ok)


def main():
    parser = argparse.ArgumentParser(description="Run fast minimum-behavior verification before sbatch.")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx4g"), help="JVM heap size flag.")
    parser.add_argument("--out-dir", default=os.path.join("results", "min_behavior"), help="Isolated output directory.")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    plots_dir = os.path.join(out_dir, "plots")
    figs_dir = os.path.join(out_dir, "figures")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)

    t_start = time.perf_counter()
    print(f"=== Faster-RPW Minimum-Behavior Verification ({out_dir}) ===\n")
    faster_rpw.ensure_jvm(args.heap)
    MappingCls = jpype.JClass("optimaltransport.Mapping")
    JavaRuntimeCls = jpype.JClass("java.lang.Runtime")

    summary_rows = []

    # ------------------------------------------------------------------
    # 1. benchmark_icml_repro.py (exact ICML design, minimal multi-point)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_repro = importlib.import_module("benchmark_icml_repro")
    orig_repro = copy.deepcopy(m_repro.SUITES)
    try:
        # Keep exact unnormalized ICML convention; sample 1 trial & 2 grid points per suite
        for sname, rows in list(m_repro.SUITES.items()):
            slim = []
            for r in rows[:2]:
                min_n = r[1] if r[7] else min(r[1], 180)
                slim.append((r[0], min_n, r[2], r[3], r[4], r[5], 1, r[7], r[8], r[9], r[10]))
            m_repro.SUITES[sname] = slim
        repro_csv = os.path.join(out_dir, "min_benchmark_icml_repro.csv")
        old_argv = sys.argv
        sys.argv = [
            "benchmark_icml_repro.py", "--suite", "all", "--no-normalize",
            f"--heap={args.heap}", "--pub-timeout", "30", "--out", repro_csv
        ]
        try:
            repro_args = m_repro.parse_args()
        finally:
            sys.argv = old_argv
        m_repro.run_benchmark_suite(repro_args)
    finally:
        m_repro.SUITES.clear()
        m_repro.SUITES.update(orig_repro)
    tot, ok_n = _verify_csv_behavior(repro_csv, "benchmark_icml_repro")
    summary_rows.append(("1. benchmark_icml_repro", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 2. benchmark_extended_suites.py (1 trial per extended geometry, n=180)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_ext = importlib.import_module("benchmark_extended_suites")
    orig_ext = copy.deepcopy(m_ext.SUITES)
    try:
        for sname, rows in list(m_ext.SUITES.items()):
            seen_ds = set()
            slim = []
            for r in rows:
                if r[8] in seen_ds:
                    continue
                seen_ds.add(r[8])
                slim.append((r[0], min(r[1], 180), r[2], r[3], r[4], r[5], 1, False, r[8], r[9], False))
            m_ext.SUITES[sname] = slim
        ext_csv = os.path.join(out_dir, "min_benchmark_extended.csv")
        old_argv = sys.argv
        sys.argv = [
            "benchmark_extended_suites.py", "--suite", "all",
            f"--heap={args.heap}", "--out", ext_csv
        ]
        try:
            ext_args = m_ext.parse_args()
        finally:
            sys.argv = old_argv
        m_ext.run_extended_suites(ext_args)
    finally:
        m_ext.SUITES.clear()
        m_ext.SUITES.update(orig_ext)
    tot, ok_n = _verify_csv_behavior(ext_csv, "benchmark_extended_suites")
    summary_rows.append(("2. benchmark_extended_suites", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 3. exp_p_scaling_limit.py (p in {2, 6, 12, 16}, n=200, 1 trial)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_pscale = importlib.import_module("exp_p_scaling_limit")
    orig_pscale = copy.deepcopy(m_pscale.SUITES)
    try:
        m_pscale.SUITES["SuiteP3_FixedVsPruned"]["n_values"] = [200]
        m_pscale.SUITES["SuiteP3_FixedVsPruned"]["p_values"] = [2, 6, 12, 16]
        m_pscale.SUITES["SuiteP3_FixedVsPruned"]["trials"] = 1
        pscale_csv = os.path.join(out_dir, "min_exp_p_scaling_limit.csv")
        old_argv = sys.argv
        sys.argv = ["exp_p_scaling_limit.py", f"--heap={args.heap}", "--fixed-timeout", "30", "--out", pscale_csv]
        try:
            pscale_args = m_pscale.parse_args()
        finally:
            sys.argv = old_argv
        m_pscale.run_suite("SuiteP3_FixedVsPruned", pscale_args, MappingCls, JavaRuntimeCls, RPWMod)
    finally:
        m_pscale.SUITES.clear()
        m_pscale.SUITES.update(orig_pscale)
    tot, ok_n = _verify_csv_behavior(pscale_csv, "exp_p_scaling_limit")
    summary_rows.append(("3. exp_p_scaling_limit", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 4. exp_dimension_scaling.py (d in {2, 16, 64}, n=180, 1 trial)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_dim = importlib.import_module("exp_dimension_scaling")
    orig_dim = copy.deepcopy(m_dim.SUITES)
    try:
        m_dim.SUITES["SuiteD1_AmbientConcentration"]["n_values"] = [180]
        m_dim.SUITES["SuiteD1_AmbientConcentration"]["d_values"] = [2, 16, 64]
        m_dim.SUITES["SuiteD1_AmbientConcentration"]["p_values"] = [2]
        m_dim.SUITES["SuiteD1_AmbientConcentration"]["trials"] = 1
        dim_csv = os.path.join(out_dir, "min_exp_dimension_scaling.csv")
        old_argv = sys.argv
        sys.argv = ["exp_dimension_scaling.py", "--suite", "SuiteD1_AmbientConcentration", f"--heap={args.heap}", "--out", dim_csv]
        try:
            dim_args = m_dim.parse_args()
        finally:
            sys.argv = old_argv
        m_dim.run_suite("SuiteD1_AmbientConcentration", dim_args, MappingCls, JavaRuntimeCls, RPWMod)
    finally:
        m_dim.SUITES.clear()
        m_dim.SUITES.update(orig_dim)
    tot, ok_n = _verify_csv_behavior(dim_csv, "exp_dimension_scaling")
    summary_rows.append(("4. exp_dimension_scaling", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 5. exp_large_n_scaling.py (n in {600, 1200} across curve & surface)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_largen = importlib.import_module("exp_large_n_scaling")
    orig_largen = copy.deepcopy(m_largen.SUITES)
    try:
        m_largen.SUITES["SuiteLargeN_Local"]["configs"] = [
            ("curve_1d", 600, 16, 1, 2, 0.10, 1),
            ("curve_1d", 1200, 16, 1, 2, 0.10, 1),
            ("surface_2d", 600, 16, 2, 2, 0.10, 1),
            ("surface_2d", 1200, 16, 2, 2, 0.10, 1),
        ]
        largen_csv = os.path.join(out_dir, "min_exp_large_n.csv")
        old_argv = sys.argv
        sys.argv = ["exp_large_n_scaling.py", "--suite", "local", "--max-n", "1200", f"--heap={args.heap}", "--out", largen_csv]
        try:
            m_largen.main()
        finally:
            sys.argv = old_argv
    finally:
        m_largen.SUITES.clear()
        m_largen.SUITES.update(orig_largen)
    tot, ok_n = _verify_csv_behavior(largen_csv, "exp_large_n_scaling")
    summary_rows.append(("5. exp_large_n_scaling", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 6. exp_k_sensitivity.py (phase transition sweep: 3 k-values x 2 etas)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_ksens = importlib.import_module("exp_k_sensitivity")
    orig_ksens = copy.deepcopy(m_ksens.SUITES)
    try:
        m_ksens.SUITES["Suite_K_Sweep"] = [
            ("crescent_snow", 140, 2, 0.04, [0.0, 0.15], [0.10, 0.45, 2.0], 1),
        ]
        m_ksens.SUITES["Suite_Outlier_Spike"] = [
            ("crescent_snow", 140, 2, 0.04, [0.0, 0.10, 0.20], [0.45], 1),
        ]
        ksens_csv = os.path.join(out_dir, "min_exp_k_sensitivity.csv")
        old_argv = sys.argv
        sys.argv = ["exp_k_sensitivity.py", "--suite", "all", f"--heap={args.heap}", "--out", ksens_csv]
        try:
            m_ksens.main()
        finally:
            sys.argv = old_argv
    finally:
        m_ksens.SUITES.clear()
        m_ksens.SUITES.update(orig_ksens)
    tot, ok_n = _verify_csv_behavior(ksens_csv, "exp_k_sensitivity")
    summary_rows.append(("6. exp_k_sensitivity", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 7. exp_external_baselines.py (n in {120, 240} + p in {2, 4})
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_extbase = importlib.import_module("exp_external_baselines")
    orig_extbase = copy.deepcopy(m_extbase.SUITES)
    try:
        m_extbase.SUITES["SuiteExternal_OutlierSpike"]["n_values"] = [120, 240]
        m_extbase.SUITES["SuiteExternal_OutlierSpike"]["p_values"] = [2]
        m_extbase.SUITES["SuiteExternal_OutlierSpike"]["trials"] = 1
        m_extbase.SUITES["SuiteExternal_HighP"]["n_values"] = [150]
        m_extbase.SUITES["SuiteExternal_HighP"]["p_values"] = [2, 4]
        m_extbase.SUITES["SuiteExternal_HighP"]["trials"] = 1
        extbase_csv = os.path.join(out_dir, "min_exp_external_baselines.csv")
        old_argv = sys.argv
        sys.argv = ["exp_external_baselines.py", "--suite", "all", f"--heap={args.heap}", "--out", extbase_csv]
        try:
            m_extbase.main()
        finally:
            sys.argv = old_argv
    finally:
        m_extbase.SUITES.clear()
        m_extbase.SUITES.update(orig_extbase)
    tot, ok_n = _verify_csv_behavior(extbase_csv, "exp_external_baselines")
    summary_rows.append(("7. exp_external_baselines", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 8. exp_bin_scaling.py (delta in {0.10, 0.025, 0.01}, n=250, 2x2 factorial)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_bin = importlib.import_module("exp_bin_scaling")
    orig_bin = copy.deepcopy(m_bin.SUITES)
    try:
        m_bin.SUITES["SuiteBin1_DeltaScaling"]["n_values"] = [250]
        m_bin.SUITES["SuiteBin1_DeltaScaling"]["delta_values"] = [0.10, 0.025, 0.01]
        m_bin.SUITES["SuiteBin1_DeltaScaling"]["trials"] = 1
        bin_csv = os.path.join(out_dir, "min_exp_bin_scaling.csv")
        old_argv = sys.argv
        sys.argv = ["exp_bin_scaling.py", "--suite", "SuiteBin1_DeltaScaling", f"--heap={args.heap}", "--out", bin_csv]
        try:
            m_bin.main()
        finally:
            sys.argv = old_argv
    finally:
        m_bin.SUITES.clear()
        m_bin.SUITES.update(orig_bin)
    tot, ok_n = _verify_csv_behavior(bin_csv, "exp_bin_scaling")
    summary_rows.append(("8. exp_bin_scaling", time.perf_counter() - t0, tot, ok_n))

    # ------------------------------------------------------------------
    # 9. Render all plotting scripts into results/min_behavior/plots/
    # ------------------------------------------------------------------
    print("\n=== Rendering & Verifying All Plotting Scripts ===")
    t_plot0 = time.perf_counter()
    plot_jobs = [
        ("plot_benchmark_repro", ["plot_benchmark_repro.py", repro_csv]),
        ("plot_extended_suites", ["plot_extended_suites.py", "--csv", ext_csv, "--out", os.path.join(plots_dir, "fig_extended_suites.png")]),
        ("plot_p_scaling_limit", ["plot_p_scaling_limit.py", "--input", pscale_csv, "--figures-dir", figs_dir]),
        ("plot_dimension_scaling", ["plot_dimension_scaling.py", "--input", dim_csv, "--figures-dir", figs_dir]),
        ("plot_large_n_scaling", ["plot_large_n_scaling.py", "--csv", largen_csv, "--out", os.path.join(plots_dir, "fig_large_n_scaling.png")]),
        ("plot_k_sensitivity", ["plot_k_sensitivity.py", "--csv", ksens_csv, "--out", os.path.join(plots_dir, "fig_k_sensitivity.png")]),
        ("plot_external_baselines", ["plot_external_baselines.py", "--csv", extbase_csv, "--out", os.path.join(plots_dir, "fig_external_baselines.png")]),
        ("plot_bin_scaling", ["plot_bin_scaling.py", "--csv", bin_csv, "--out", os.path.join(plots_dir, "fig_bin_scaling.png")]),
        ("plot_transport_visuals", ["plot_transport_visuals.py", "--out-dir", plots_dir, f"--heap={args.heap}"]),
    ]
    for mod_name, argv_list in plot_jobs:
        mod = importlib.import_module(mod_name)
        old_argv = sys.argv
        sys.argv = argv_list
        try:
            mod.main()
        finally:
            sys.argv = old_argv

    rendered_pngs = glob.glob(os.path.join(plots_dir, "*.png")) + glob.glob(os.path.join(figs_dir, "*.png"))
    assert len(rendered_pngs) >= 8, f"Expected >= 8 rendered PNGs, found {len(rendered_pngs)}"

    print("\n" + "=" * 72)
    print(f"{'Experiment Module':<32} | {'Elapsed':>8} | {'Rows':>6} | {'OK':>6}")
    print("-" * 72)
    for label, elapsed, tot, ok_n in summary_rows:
        print(f"{label:<32} | {elapsed:>7.2f}s | {tot:>6d} | {ok_n:>6d}")
    print("-" * 72)
    print(f"{'All 9 Plot Scripts':<32} | {time.perf_counter() - t_plot0:>7.2f}s | {len(rendered_pngs):>4d} PNGs rendered")
    print(f"Total End-to-End Runtime: {time.perf_counter() - t_start:.2f}s")
    print(f"Artifacts saved in: {out_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
