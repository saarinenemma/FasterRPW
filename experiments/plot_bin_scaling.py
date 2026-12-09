"""
================================================================================
FILE: experiments/plot_bin_scaling.py
PURPOSE:
  Renders deterministic publication figure results/plots/fig_bin_scaling.png
  comparing RPW_Bin against RPW_Pruned and RPW_ICML_Fixed across additive
  tolerance delta (outer Gabow-Tarjan queries and wall-clock runtime vs 1/delta).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/exp_bin_scaling.py (CSV output schema)

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_8_bin_scaling.sh
  - experiments/jobs/arc_8_bin_scaling.sbatch
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_bin_scaling.py [--csv PATH] [--out PATH]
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


def find_latest_csv(pattern="results/exp_bin_scaling_*.csv"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV matching {pattern} found.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Render deterministic RPW_Bin scaling figure.")
    parser.add_argument("--csv", default=None, help="Input benchmark CSV path (defaults to latest).")
    parser.add_argument("--out", default="results/plots/fig_bin_scaling.png", help="Deterministic output PNG path.")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "OK"].copy()
    if df.empty:
        raise RuntimeError(f"No OK rows found in {csv_path}")

    df["inv_delta"] = 1.0 / df["delta"]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)

    styles = {
        "RPW_Bin": ("#0f766e", "o", "-", "RPW-Bin (Tube Bisection + Pruning)"),
        "RPW_Bin_Unpruned": ("#0284c7", "d", "-.", "RPW-Bin (Tube Bisection Only)"),
        "RPW_Pruned": ("#1d4ed8", "s", "--", "RPW-Pruned (Linear Grid)"),
        "RPW_ICML_Fixed": ("#b45309", "^", ":", "RPW-Fixed (Dense Grid)"),
    }

    for method, (color, marker, ls, label) in styles.items():
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        grp = sub.groupby("inv_delta", as_index=False).agg(
            guesses_mean=("guesses", "mean"),
            guesses_std=("guesses", "std"),
            wall_mean=("wall_s", "mean"),
            wall_std=("wall_s", "std"),
        ).sort_values("inv_delta")

        ax1.errorbar(
            grp["inv_delta"], grp["guesses_mean"], yerr=grp["guesses_std"].fillna(0.0),
            color=color, marker=marker, linestyle=ls, linewidth=2.0, capsize=3, label=label
        )
        ax2.errorbar(
            grp["inv_delta"], grp["wall_mean"], yerr=grp["wall_std"].fillna(0.0),
            color=color, marker=marker, linestyle=ls, linewidth=2.0, capsize=3, label=label
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Inverse Tolerance $1 / \delta$ (log scale)")
    ax1.set_ylabel("Outer Gabow-Tarjan Queries (log scale)")
    ax1.set_title("A. Outer Oracle Query Complexity")
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Inverse Tolerance $1 / \delta$ (log scale)")
    ax2.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax2.set_title("B. End-to-End Wall-Clock Scaling")
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
