"""
================================================================================
FILE: experiments/plot_extended_suites.py
PURPOSE:
  Renders a deterministic 2-panel summary figure (results/plots/fig_extended_suites.png)
  comparing RPW_Pruned vs RPW_ICML_Fixed runtime speedup and edge-pruning percentage
  across extended geometry suites (MNIST, clustered, concentric rings, high-d).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/benchmark_extended_suites.py (CSV output schema)

REFERENCED BY (Internal files that import/call/reference this file):
  - experiments/jobs/local_2_extended.sh
  - experiments/jobs/arc_2_extended.sbatch
  - tests/test_experiments_smoke.py

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_extended_suites.py [--csv PATH] [--out PATH]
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
    files = sorted(glob.glob("results/benchmark_extended_*.csv"), key=os.path.getmtime)
    if not files:
        raise FileNotFoundError("No results/benchmark_extended_*.csv found.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot extended suites pruning & speedup results.")
    parser.add_argument("--csv", default=None, help="Path to benchmark_extended CSV (defaults to latest).")
    parser.add_argument("--out", default="results/plots/fig_extended_suites.png", help="Deterministic output PNG path.")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    ok = df[df["status"] == "OK"].copy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=220)

    # Panel A: Wall-clock runtime by dataset (RPW_Pruned vs RPW_ICML_Fixed)
    ax = axes[0]
    datasets = list(dict.fromkeys(ok["dataset"].astype(str)))
    x = np.arange(len(datasets))
    width = 0.36

    active_methods = [
        m for m in [
            ("RPW_ICML_Fixed", "RPW-Fixed (Unpruned)", "#2b5c8f"),
            ("RPW_Pruned", "RPW-Pruned (Lossless)", "#1b9e77"),
            ("RPW_Bin", "RPW-Bin (Bisection + Pruned)", "#0f766e"),
        ] if not ok[ok["method"] == m[0]].empty
    ]
    width = 0.78 / max(1, len(active_methods))
    for idx, (method, label, color) in enumerate(active_methods):
        sub = ok[ok["method"] == method]
        means = [sub[sub["dataset"] == ds]["wall_s"].mean() if not sub[sub["dataset"] == ds].empty else 0.0 for ds in datasets]
        ax.bar(x + (idx - 0.5 * (len(active_methods) - 1)) * width, means, width, label=label, color=color, alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Wall-Clock Runtime (s)", fontsize=10, fontweight="bold")
    ax.set_title("A. Runtime Across Extended Geometries", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    # Panel B: Average pruned edge percentage for RPW_Pruned
    ax2 = axes[1]
    pruned = ok[ok["method"] == "RPW_Pruned"]
    pcts = [pruned[pruned["dataset"] == ds]["pruned_pct"].mean() if not pruned[pruned["dataset"] == ds].empty else 0.0 for ds in datasets]
    bars = ax2.bar(x, pcts, width=0.52, color="#d95f02", alpha=0.88)
    for bar, val in zip(bars, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0, max(105.0, max(pcts, default=0.0) + 12.0))
    ax2.set_ylabel("Pruned Candidate Edges (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Geometric Edge Pruning Efficiency", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
