"""
FILE: experiments/plot_k_sensitivity.py
PURPOSE: Render 3-panel publication figure (fig_k_sensitivity.png) illustrating the
         RPW outlier-penalty (k) phase transition, outlier-rejection F1 plateau,
         and fixed-k graceful degradation across shifting contamination rates.
INTERNAL DEPENDENCIES:
  - experiments/exp_k_sensitivity.py (CSV output schema)
REFERENCED BY:
  - experiments/jobs/local_6_k_sensitivity.sh
  - experiments/jobs/arc_6_k_sensitivity.sbatch
  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  - main() CLI: python -u experiments/plot_k_sensitivity.py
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
    files = sorted(glob.glob("results/exp_k_sensitivity_*.csv"), key=os.path.getmtime)
    if not files:
        raise FileNotFoundError("No results/exp_k_sensitivity_*.csv found. Run exp_k_sensitivity.py first.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Plot RPW k-sensitivity and outlier robustness results.")
    parser.add_argument("--csv", default=None, help="Path to exp_k_sensitivity CSV (defaults to latest)")
    parser.add_argument("--out", default="results/plots/fig_k_sensitivity.png", help="Output PNG path")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "OK"].copy()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)

    # Panel A: Phase transition of unmatched mass vs k (RPW_Pruned on crescent_snow)
    ax = axes[0]
    sub_a = df[(df["suite"] == "Suite_K_Sweep") & (df["method"] == "RPW_Pruned")]
    if sub_a.empty:
        sub_a = df[df["method"] == "RPW_Pruned"]
    ds_a = "crescent_snow" if "crescent_snow" in sub_a["dataset"].values else sub_a["dataset"].iloc[0]
    sub_a = sub_a[sub_a["dataset"] == ds_a]

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77"]
    for idx, (eta_val, grp) in enumerate(sub_a.groupby("eta_true")):
        agg = grp.groupby("k")["unmatched_frac"].mean().reset_index()
        c = colors[idx % len(colors)]
        ax.plot(agg["k"], agg["unmatched_frac"] * 100.0, marker="o", lw=2.0, color=c, label=rf"True outlier rate $\eta={eta_val * 100:.0f}$%")
        ax.axhline(eta_val * 100.0, ls="--", lw=1.1, color=c, alpha=0.65)

    ax.set_xscale("log")
    ax.set_xlabel("Outlier Penalty Parameter $k$ (log scale)", fontsize=10, fontweight="bold")
    ax.set_ylabel(r"Recovered Unmatched Mass $1 - \alpha^*(k)$ (%)", fontsize=10, fontweight="bold")
    ax.set_title("A. Phase Transition Across Penalty $k$", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Outlier detection F1 vs k
    ax = axes[1]
    sub_b = sub_a[sub_a["eta_true"] > 0]
    if sub_b.empty:
        sub_b = sub_a
    for idx, (eta_val, grp) in enumerate(sub_b.groupby("eta_true")):
        agg = grp.groupby("k")["outlier_f1"].mean().reset_index()
        c = colors[(idx + 1) % len(colors)]
        ax.plot(agg["k"], agg["outlier_f1"], marker="s", lw=2.0, color=c, label=rf"$\eta={eta_val * 100:.0f}$% outliers")

    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Outlier Penalty Parameter $k$ (log scale)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Outlier Rejection F1-Score", fontsize=10, fontweight="bold")
    ax.set_title("B. Outlier Identification Accuracy vs. $k$", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel C: Fixed-k graceful degradation across outlier spikes
    ax = axes[2]
    sub_c = df[(df["suite"] == "Suite_Outlier_Spike") & (df["method"] == "RPW_Pruned")]
    if sub_c.empty:
        sub_c = sub_a
    ds_c = "crescent_snow" if "crescent_snow" in sub_c["dataset"].values else sub_c["dataset"].iloc[0]
    sub_c = sub_c[sub_c["dataset"] == ds_c]

    etas = sorted(sub_c["eta_true"].unique())
    ax.plot(np.array(etas) * 100.0, np.array(etas) * 100.0, "k--", lw=1.3, label=r"Ideal tracking ($1-\alpha^* = \eta$)")
    for idx, (k_val, grp) in enumerate(sub_c.groupby("k")):
        agg = grp.groupby("eta_true")["unmatched_frac"].mean().reset_index()
        c = colors[idx % len(colors)]
        ax.plot(agg["eta_true"] * 100.0, agg["unmatched_frac"] * 100.0, marker="^", lw=2.0, color=c, label=f"Fixed $k={k_val:.2f}$")

    ax.set_xlabel(r"True Outlier Contamination $\eta$ (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Recovered Unmatched Mass (%)", fontsize=10, fontweight="bold")
    ax.set_title("C. Fixed-$k$ Graceful Degradation Under Spikes", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(args.out, dpi=220)
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
