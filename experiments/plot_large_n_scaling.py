"""
================================================================================
FILE: experiments/plot_large_n_scaling.py
PURPOSE:
  Renders a deterministic 2-panel scaling figure (results/plots/fig_large_n_scaling.png)
  showing large-n wall-clock runtime scaling (up to n=10,000+) and peak JVM/RSS
  memory footprint for RPW_Pruned vs RPW_ICML_Fixed.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/exp_large_n_scaling.py (CSV output schema)

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_5_large_n.sh
  - experiments/jobs/arc_5_large_n.sbatch
  - tests/test_experiments_smoke.py

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_large_n_scaling.py [--csv PATH] [--out PATH]
================================================================================
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_latest_csv():
    files = sorted(glob.glob("results/exp_large_n_*.csv"), key=os.path.getmtime)
    if not files:
        raise FileNotFoundError("No results/exp_large_n_*.csv found.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot large-n scaling runtime and memory footprint.")
    parser.add_argument("--csv", default=None, help="Path to exp_large_n CSV (defaults to latest).")
    parser.add_argument("--out", default="results/plots/fig_large_n_scaling.png", help="Deterministic output PNG path.")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    ok = df[df["status"] == "OK"].copy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=220)

    styles = {
        "RPW_Pruned": ("RPW-Pruned (Lossless)", "#1b9e77", "o", "-"),
        "RPW_ICML_Fixed": ("RPW-Fixed (64-bit)", "#2b5c8f", "s", "--"),
    }

    for method, (label, color, marker, ls) in styles.items():
        sub = ok[ok["method"] == method]
        if sub.empty:
            continue
        agg = sub.groupby("n").agg(
            t_mean=("wall_s", "mean"),
            t_std=("wall_s", "std"),
            mem_mean=("jvm_mb", "mean"),
        ).reset_index().sort_values("n")

        axes[0].errorbar(
            agg["n"], agg["t_mean"], yerr=agg["t_std"].fillna(0.0),
            label=label, color=color, marker=marker, ls=ls, lw=2.0, capsize=3
        )
        axes[1].plot(
            agg["n"], agg["mem_mean"],
            label=label, color=color, marker=marker, ls=ls, lw=2.0
        )

    axes[0].set_xlabel("Sample Size $n$", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Wall-Clock Runtime (s)", fontsize=10, fontweight="bold")
    axes[0].set_title("A. Large-$n$ Wall-Clock Scaling", fontsize=11, fontweight="bold")
    axes[0].grid(True, which="both", ls=":", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel("Sample Size $n$", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("JVM Heap Used (MiB)", fontsize=10, fontweight="bold")
    axes[1].set_title("B. JVM Memory Footprint vs. $n$", fontsize=11, fontweight="bold")
    axes[1].grid(True, which="both", ls=":", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
