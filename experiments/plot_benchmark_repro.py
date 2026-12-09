"""
================================================================================
FILE: experiments/plot_benchmark_repro.py
PURPOSE:
  Generates publication-ready figures from CSV outputs produced by benchmark_icml_repro.py and benchmark_extended_suites.py (runtime vs n, runtime vs p, error vs delta, and pruning savings).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/benchmark_icml_repro.py
  - experiments/benchmark_extended_suites.py

REFERENCED BY (Internal files that import/call/reference this file):
  - None (top-level CLI / standalone entry point)

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --csv / --out-dir to load benchmark CSVs and render PDF/PNG plots.
================================================================================

NOTES / ORIGINAL DOCSTRING:
plot_benchmark_repro.py
Generates publication-ready figures (PNG + PDF) and LaTeX/Markdown tables
from results/benchmark_icml_repro_*.csv.

Usage:
  python plot_benchmark_repro.py
  python plot_benchmark_repro.py results/benchmark_icml_repro_2026-12-04-17-27.csv
"""

import os
import sys
import glob
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Clean publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

METHOD_STYLE = {
    "RPW_Pruned":           {"label": "RPW-Pruned (Ours)",        "color": "#1b9e77", "marker": "^", "ls": "-"},
    "RPW_Bin":              {"label": "RPW-Bin (Ours)",           "color": "#0f766e", "marker": "v", "ls": "-"},
    "RPW_ICML_Fixed":       {"label": "ICML 2025 (64-bit Fixed)", "color": "#1b6ca8", "marker": "o", "ls": "--"},
    "RPW_ICML_PubRepo":     {"label": "ICML 2025 (Pub Snapshot)", "color": "#7f8c8d", "marker": "s", "ls": "--"},
    "RPW_LMR":              {"label": "RPW-LMR (Raghvendra '24)", "color": "#d9534f", "marker": "^", "ls": "-"},
    "Approx_FixedAlpha_PW": {"label": "Fixed-α Partial PW",       "color": "#e67e22", "marker": "d", "ls": ":"},
    "Exact_RPW_LP":         {"label": "Exact RPW (HiGHS LP)",     "color": "#2e7d32", "marker": "P", "ls": "-."},
}


def load_latest_csv(cli_path=None):
    if cli_path and os.path.exists(cli_path):
        return cli_path
    files = sorted(glob.glob("results/benchmark_icml_repro_*.csv"))
    if not files:
        raise FileNotFoundError("No results/benchmark_icml_repro_*.csv found.")
    return files[-1]


def fmt_mean_std(series, decimals=2, suffix=""):
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if len(valid) == 0:
        return "—"
    if len(valid) == 1:
        return f"{valid.iloc[0]:.{decimals}f}{suffix}"
    return f"{valid.mean():.{decimals}f} ± {valid.std(ddof=1):.{decimals}f}{suffix}"


def build_tables(df, out_dir):
    md_lines = []
    tex_lines = []

    # ------------------------------------------------------------------
    # TABLE 1: Suite A — Exact Oracle Verification (n = 80, delta = 0.05)
    # ------------------------------------------------------------------
    sub_a = df[df["suite"] == "SuiteA_ExactOracle"].copy()
    if not sub_a.empty:
        md_lines.append("### Table 1: Exactness Audit vs. HiGHS LP Oracle ($n=80, d=2, \\delta=0.05$)\n")
        md_lines.append("| Dataset | $p$ | Method | Status | $\\hat{w}$ | $|\\hat{w} - w^*|$ | Wall Time (s) |")
        md_lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")

        tex_lines.append("% Table 1: Exactness Audit")
        tex_lines.append("\\begin{tabular}{lclcccc}")
        tex_lines.append("\\toprule")
        tex_lines.append("Dataset & $p$ & Method & Status & $\\hat{w}$ & $|\\hat{w} - w^*|$ & Wall (s) \\\\")
        tex_lines.append("\\midrule")

        for (ds, p, method), grp in sub_a.groupby(["dataset", "p", "method"], sort=False):
            statuses = grp["status"].unique()
            ok_grp = grp[grp["status"] == "OK"]
            label = METHOD_STYLE.get(method, {}).get("label", method)
            if ok_grp.empty:
                st = statuses[0]
                w_str, err_str, t_str = "—", "—", f">{grp['wall_s'].max():.0f}s" if "TIMEOUT" in st else "—"
            else:
                st = "OK"
                w_str = fmt_mean_std(ok_grp["w_hat"], 4)
                err_str = fmt_mean_std(ok_grp["abs_err"], 4)
                t_str = fmt_mean_std(ok_grp["wall_s"], 3)
            md_lines.append(f"| {ds} | {p} | {label} | {st} | {w_str} | {err_str} | {t_str} |")
            tex_lines.append(f"{ds.replace('_', '\\_')} & {p} & {label} & {st} & {w_str} & {err_str} & {t_str} \\\\")

        tex_lines.append("\\bottomrule\n\\end{tabular}\n")
        md_lines.append("")

    # ------------------------------------------------------------------
    # TABLE 2: Suite B — Appendix C Figure 2 (n in {1000,2000,3000}, p in {2,3,4})
    # ------------------------------------------------------------------
    sub_b = df[df["suite"] == "SuiteB_AppendixC_Fig2"].copy()
    if not sub_b.empty:
        md_lines.append("### Table 2: Appendix C Scaling Sweep (`HalfSpace_2D`, $\\delta = 0.10$)\n")
        md_lines.append("| $n$ | $p$ | Method | Status | $\\hat{w}$ | Wall Time (s) | GT Phases | Peak JVM (MB) | Speedup vs. LMR |")
        md_lines.append("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        tex_lines.append("% Table 2: Appendix C Figure 2 Scaling Sweep")
        tex_lines.append("\\begin{tabular}{cclcccccc}")
        tex_lines.append("\\toprule")
        tex_lines.append("$n$ & $p$ & Method & Status & $\\hat{w}$ & Wall (s) & GT Phases & Peak JVM (MB) & Speedup \\\\")
        tex_lines.append("\\midrule")

        for (n_val, p_val), np_grp in sub_b.groupby(["n", "p"], sort=True):
            lmr_ok = np_grp[(np_grp["method"] == "RPW_LMR") & (np_grp["status"] == "OK")]
            lmr_mean_t = pd.to_numeric(lmr_ok["wall_s"], errors="coerce").mean() if not lmr_ok.empty else np.nan

            for method in ["RPW_Pruned", "RPW_Bin", "RPW_ICML_Fixed", "RPW_ICML_PubRepo", "RPW_LMR", "Approx_FixedAlpha_PW"]:
                grp = np_grp[np_grp["method"] == method]
                if grp.empty:
                    continue
                label = METHOD_STYLE.get(method, {}).get("label", method)
                ok_grp = grp[grp["status"] == "OK"]
                if ok_grp.empty:
                    st = grp["status"].iloc[0]
                    w_str, t_str, it_str, mem_str, spd_str = "—", st, "—", "—", "—"
                else:
                    st = "OK"
                    w_str = fmt_mean_std(ok_grp["w_hat"], 4)
                    mean_t = pd.to_numeric(ok_grp["wall_s"], errors="coerce").mean()
                    t_str = fmt_mean_std(ok_grp["wall_s"], 2)
                    it_valid = pd.to_numeric(ok_grp["gt_iters"], errors="coerce")
                    it_str = f"{it_valid.mean():.0f}" if (it_valid > 0).any() else "—"
                    mem_valid = pd.to_numeric(ok_grp["jvm_mb"], errors="coerce")
                    mem_str = f"{mem_valid.mean():.1f}" if (mem_valid > 0).any() else "—"
                    if method == "RPW_ICML_Fixed":
                        if not np.isnan(lmr_mean_t):
                            spd_str = f"{lmr_mean_t / mean_t:.2f}×"
                        elif (np_grp["method"] == "RPW_LMR").any():
                            spd_str = "∞ (LMR OOM)"
                        else:
                            spd_str = "—"
                    else:
                        spd_str = "1.00×" if method == "RPW_LMR" else "—"

                md_lines.append(f"| {n_val} | {p_val} | {label} | {st} | {w_str} | {t_str} | {it_str} | {mem_str} | {spd_str} |")
                tex_lines.append(f"{n_val} & {p_val} & {label} & {st} & {w_str} & {t_str} & {it_str} & {mem_str} & {spd_str.replace('×', '$\\times$').replace('∞', '$\\infty$')} \\\\")

        tex_lines.append("\\bottomrule\n\\end{tabular}\n")
        md_lines.append("")

    # ------------------------------------------------------------------
    # TABLE 3: Suite C — Appendix C Figure 3 (delta sweep, n = 1000, p = 3)
    # ------------------------------------------------------------------
    sub_c = df[df["suite"] == "SuiteC_AppendixC_Fig3"].copy()
    if not sub_c.empty:
        md_lines.append("### Table 3: Accuracy Parameter $\\delta$ Sensitivity (`HalfSpace_2D`, $n=1000, p=3$)\n")
        md_lines.append("| $\\delta$ | Method | Status | $\\hat{w}$ | Wall Time (s) | GT Phases | Peak JVM (MB) |")
        md_lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

        tex_lines.append("% Table 3: Delta Sensitivity Sweep")
        tex_lines.append("\\begin{tabular}{clccccc}")
        tex_lines.append("\\toprule")
        tex_lines.append("$\\delta$ & Method & Status & $\\hat{w}$ & Wall (s) & GT Phases & Peak JVM (MB) \\\\")
        tex_lines.append("\\midrule")

        for (del_val, method), grp in sub_c.groupby(["delta", "method"], sort=False):
            ok_grp = grp[grp["status"] == "OK"]
            if ok_grp.empty and "SKIP" in str(grp["status"].iloc[0]):
                continue
            label = METHOD_STYLE.get(method, {}).get("label", method)
            if ok_grp.empty:
                st = grp["status"].iloc[0]
                w_str, t_str, it_str, mem_str = "—", st, "—", "—"
            else:
                st = "OK"
                w_str = fmt_mean_std(ok_grp["w_hat"], 4)
                t_str = fmt_mean_std(ok_grp["wall_s"], 2)
                it_valid = pd.to_numeric(ok_grp["gt_iters"], errors="coerce")
                it_str = f"{it_valid.mean():.0f}" if (it_valid > 0).any() else "—"
                mem_valid = pd.to_numeric(ok_grp["jvm_mb"], errors="coerce")
                mem_str = f"{mem_valid.mean():.1f}" if (mem_valid > 0).any() else "—"
            md_lines.append(f"| {del_val:.2f} | {label} | {st} | {w_str} | {t_str} | {it_str} | {mem_str} |")
            tex_lines.append(f"{del_val:.2f} & {label} & {st} & {w_str} & {t_str} & {it_str} & {mem_str} \\\\")

        tex_lines.append("\\bottomrule\n\\end{tabular}\n")

    md_text = "\n".join(md_lines)
    tex_text = "\n".join(tex_lines)

    with open(os.path.join(out_dir, "tables_benchmark_repro.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(os.path.join(out_dir, "tables_benchmark_repro.tex"), "w", encoding="utf-8") as f:
        f.write(tex_text)

    print(md_text)


def plot_suite_b(df, out_dir):
    sub_b = df[df["suite"] == "SuiteB_AppendixC_Fig2"].copy()
    if sub_b.empty:
        return

    n_values = sorted(sub_b["n"].unique())
    fig, axes = plt.subplots(2, len(n_values), figsize=(4.8 * len(n_values), 7.6), sharex=True)
    if len(n_values) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    methods_to_plot = ["RPW_Pruned", "RPW_Bin", "RPW_ICML_Fixed", "RPW_LMR", "RPW_ICML_PubRepo"]

    for col, n_val in enumerate(n_values):
        ax_t = axes[0, col]
        ax_m = axes[1, col]
        sub_n = sub_b[sub_b["n"] == n_val]

        for method in methods_to_plot:
            st = METHOD_STYLE[method]
            m_df = sub_n[sub_n["method"] == method]
            if m_df.empty:
                continue

            ok_df = m_df[m_df["status"] == "OK"].copy()
            if not ok_df.empty:
                agg = ok_df.groupby("p").agg(
                    t_mean=("wall_s", "mean"),
                    t_std=("wall_s", "std"),
                    m_mean=("jvm_mb", "mean"),
                    m_std=("jvm_mb", "std"),
                ).reset_index()

                ax_t.errorbar(
                    agg["p"], agg["t_mean"], yerr=agg["t_std"].fillna(0.0),
                    label=st["label"], color=st["color"], marker=st["marker"],
                    linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3
                )
                if (agg["m_mean"] > 0).any():
                    ax_m.errorbar(
                        agg["p"], agg["m_mean"] / 1024.0, yerr=(agg["m_std"].fillna(0.0)) / 1024.0,
                        label=st["label"], color=st["color"], marker=st["marker"],
                        linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3
                    )

            # Annotate OOM failures explicitly
            oom_df = m_df[m_df["status"] == "OOM"]
            if not oom_df.empty:
                p_oom = int(oom_df["p"].iloc[0])
                ax_t.scatter([p_oom], [ax_t.get_ylim()[1] * 0.92], color=st["color"], marker="X", s=110, zorder=6)
                ax_t.annotate(
                    f"LMR OOM\n(>12 GB)", xy=(p_oom, ax_t.get_ylim()[1] * 0.92),
                    xytext=(p_oom - 0.55, ax_t.get_ylim()[1] * 0.72),
                    arrowprops=dict(arrowstyle="->", color=st["color"], lw=1.2),
                    fontsize=8.5, fontweight="bold", color=st["color"]
                )
                ax_m.axhline(12.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
                ax_m.scatter([p_oom], [12.0], color=st["color"], marker="X", s=110, zorder=6)
                ax_m.annotate(
                    "OOM (>12 GB)", xy=(p_oom, 12.0), xytext=(p_oom - 0.65, 10.2),
                    arrowprops=dict(arrowstyle="->", color=st["color"], lw=1.2),
                    fontsize=8.5, fontweight="bold", color=st["color"]
                )

        ax_t.set_title(f"$n = {n_val:,}$ ($\\delta = 0.10$)")
        ax_t.set_xticks([2, 3, 4])
        ax_m.set_xticks([2, 3, 4])
        ax_m.set_xlabel("Wasserstein Order $p$")
        if col == 0:
            ax_t.set_ylabel("Wall-Clock Runtime (s)")
            ax_m.set_ylabel("Peak JVM Heap (GB)")
            ax_t.legend(loc="upper left", frameon=True)

    fig.suptitle("ICML 2025 Appendix C Reproduction: Runtime & Memory Scaling vs. $p$", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig1_appendixC_p_scaling.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_suite_c(df, out_dir):
    sub_c = df[(df["suite"] == "SuiteC_AppendixC_Fig3") & (df["status"] == "OK")].copy()
    if sub_c.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    for method in ["RPW_Pruned", "RPW_Bin", "RPW_ICML_Fixed", "RPW_LMR"]:
        st = METHOD_STYLE[method]
        m_df = sub_c[sub_c["method"] == method]
        if m_df.empty:
            continue
        agg = m_df.groupby("delta").agg(
            t_mean=("wall_s", "mean"),
            t_std=("wall_s", "std"),
            it_mean=("gt_iters", "mean"),
            it_std=("gt_iters", "std"),
        ).reset_index().sort_values("delta", ascending=False)

        ax1.errorbar(
            agg["delta"], agg["t_mean"], yerr=agg["t_std"].fillna(0.0),
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3
        )
        ax2.errorbar(
            agg["delta"], agg["it_mean"], yerr=agg["it_std"].fillna(0.0),
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=2.0, markersize=6, capsize=3
        )

    for ax, ylabel, title in [
        (ax1, "Wall-Clock Runtime (s)", "Runtime vs. Accuracy Parameter $\\delta$"),
        (ax2, "Total Gabow–Tarjan Phases", "GT Phases vs. Accuracy Parameter $\\delta$"),
    ]:
        ax.invert_xaxis()
        ax.set_xlabel("Additive Accuracy $\\delta$ (tighter $\\rightarrow$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Sensitivity to Accuracy Parameter $\\delta$ (`HalfSpace_2D`, $n=1{,}000, p=3$)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig2_appendixC_delta_scaling.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_suite_a(df, out_dir):
    sub_a = df[(df["suite"] == "SuiteA_ExactOracle") & (df["status"] == "OK")].copy()
    sub_a = sub_a[sub_a["method"] != "Exact_RPW_LP"]
    if sub_a.empty:
        return

    sub_a["config"] = sub_a["dataset"] + "\n(p=" + sub_a["p"].astype(str) + ")"
    configs = list(dict.fromkeys(sub_a["config"]))
    methods = [m for m in ["RPW_ICML_Fixed", "RPW_LMR", "Approx_FixedAlpha_PW"] if m in sub_a["method"].unique()]

    x = np.arange(len(configs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    for i, method in enumerate(methods):
        st = METHOD_STYLE[method]
        means = []
        for cfg in configs:
            vals = pd.to_numeric(sub_a[(sub_a["config"] == cfg) & (sub_a["method"] == method)]["abs_err"], errors="coerce")
            means.append(vals.mean() if not vals.empty else 0.0)
        ax.bar(x + (i - 1) * width, means, width, label=st["label"], color=st["color"], alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Mean Absolute Error $|\\hat{w} - w^*|$ vs. LP Oracle")
    ax.set_title("Exactness Verification Against HiGHS LP Oracle ($n=80, \\delta=0.05$)")
    ax.legend(frameon=True)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig3_oracle_accuracy.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    csv_path = load_latest_csv(sys.argv[1] if len(sys.argv) > 1 else None)
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading benchmark CSV: {csv_path}\n")

    df = pd.read_csv(csv_path)
    build_tables(df, out_dir)
    plot_suite_b(df, out_dir)
    plot_suite_c(df, out_dir)
    plot_suite_a(df, out_dir)
    print(f"\nSaved figures and tables to: {out_dir}/")


if __name__ == "__main__":
    main()