"""
================================================================================
FILE: experiments/plot_external_baselines.py
PURPOSE:
  Renders a deterministic 2-panel comparison figure (results/plots/fig_external_baselines.png)
  comparing RPW_Pruned and RPW_ICML_Fixed against Lambda-ROBOT and Sinkhorn UOT
  across sample size n (outlier spike suite) and Wasserstein order p (high-p suite).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/exp_external_baselines.py (CSV output schema)

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_7_external.sh
  - experiments/jobs/arc_7_external.sbatch
  - tests/test_experiments_smoke.py

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_external_baselines.py [--csv PATH] [--out PATH]
================================================================================
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def find_latest_csv():
    files = sorted(glob.glob("results/exp_external_baselines_*.csv"), key=os.path.getmtime)
    if not files:
        raise FileNotFoundError("No results/exp_external_baselines_*.csv found.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot external outlier-robust OT baseline comparisons.")
    parser.add_argument("--csv", default=None, help="Path to exp_external_baselines CSV (defaults to latest).")
    parser.add_argument("--out", default="results/plots/fig_external_baselines.png", help="Deterministic output PNG path.")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    ok = df[df["status"] == "OK"].copy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=220)

    styles = {
        "RPW_Pruned": ("RPW-Pruned (Ours)", "#1b9e77", "o", "-"),
        "RPW_Bin": ("RPW-Bin (Ours)", "#0f766e", "v", "-"),
        "RPW_ICML_Fixed": ("RPW-Fixed (ICML '25)", "#2b5c8f", "s", "--"),
        "Lambda_ROBOT": ("Lambda-ROBOT (EMD)", "#d95f02", "^", "-."),
        "Sinkhorn_UOT": ("Sinkhorn UOT (Entropic)", "#7570b3", "d", ":"),
        "RPW_LMR": ("RPW-LMR (ICML '24)", "#e7298a", "v", "--"),
    }

    # Panel A: Runtime vs n on outlier spike suite (or fallback to all rows)
    sub_a = ok[ok["suite"] == "SuiteExternal_OutlierSpike"]
    if sub_a.empty:
        sub_a = ok
    for method, (label, color, marker, ls) in styles.items():
        m_df = sub_a[sub_a["method"] == method]
        if m_df.empty:
            continue
        agg = m_df.groupby("n")["wall_s"].mean().reset_index().sort_values("n")
        axes[0].plot(agg["n"], agg["wall_s"], label=label, color=color, marker=marker, ls=ls, lw=2.0)

    axes[0].set_xlabel("Sample Size $n$", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Mean Wall-Clock Runtime (s)", fontsize=10, fontweight="bold")
    axes[0].set_title("A. Runtime Under 10% Outlier Spikes", fontsize=11, fontweight="bold")
    axes[0].grid(True, which="both", ls=":", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # Panel B: Runtime vs Wasserstein order p on high-p suite (or fallback)
    sub_b = ok[ok["suite"] == "SuiteExternal_HighP"]
    if sub_b.empty:
        sub_b = ok
    for method, (label, color, marker, ls) in styles.items():
        m_df = sub_b[sub_b["method"] == method]
        if m_df.empty:
            continue
        agg = m_df.groupby("p")["wall_s"].mean().reset_index().sort_values("p")
        axes[1].plot(agg["p"], agg["wall_s"], label=label, color=color, marker=marker, ls=ls, lw=2.0)

    axes[1].set_xlabel("Wasserstein Order $p$", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Mean Wall-Clock Runtime (s)", fontsize=10, fontweight="bold")
    axes[1].set_title("B. Runtime Scaling Across Order $p$", fontsize=11, fontweight="bold")
    axes[1].grid(True, which="both", ls=":", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
