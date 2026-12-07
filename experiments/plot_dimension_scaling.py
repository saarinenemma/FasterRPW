"""
================================================================================
FILE: experiments/plot_dimension_scaling.py
PURPOSE:
  Generates figures from exp_dimension_scaling.py CSV outputs illustrating distance concentration in high ambient d, pruning preservation on low-dimensional manifolds, and outlier filtering.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/exp_dimension_scaling.py

REFERENCED BY (Internal files that import/call/reference this file):
  - None (top-level CLI / standalone entry point)

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --csv / --out-dir to load dimension-scaling CSVs and render PDF/PNG plots.
================================================================================

NOTES / ORIGINAL DOCSTRING:
experiments/plot_dimension_scaling.py

Generates publication-ready dimension-scaling figures (results/figures/) and
Markdown/LaTeX summary tables (results/) from `exp_dimension_scaling_*.csv`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "Matplotlib is required for plotting. Install via: pip install -e '.[plots]'"
    ) from exc


@dataclass
class DimRow:
    suite: str
    geometry: str
    noise_type: str
    n: int
    d: int
    p: int
    delta: float
    k: float
    trial: int
    dist_mean: float | None
    dist_cv: float | None
    clean_w_hat: float | None
    full_wp: float | None
    recovery_err: float | None
    solver: str
    status: str
    w_hat: float | None
    wall_s: float | None
    java_s: float | None
    guesses: int | None
    pruned_pct: float | None
    gt_iters: int | None
    jvm_mb: float | None


def _f(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in {"nan", "none", "null", "na", "inf", "-inf"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _i(val: str | None) -> int | None:
    v = _f(val)
    return int(round(v)) if v is not None else None


def _norm_solver(raw: str) -> str:
    low = raw.strip().lower()
    if "prun" in low:
        return "RPW-Pruned"
    if "lmr" in low:
        return "RPW-LMR"
    if "fixed" in low or "icml" in low:
        return "RPW-fixed"
    return raw.strip()


def find_latest_csv(results_dir: str) -> str:
    matches = sorted(glob.glob(os.path.join(results_dir, "exp_dimension_scaling_*.csv")))
    if not matches:
        raise FileNotFoundError(f"No exp_dimension_scaling_*.csv files found in {results_dir}")
    return matches[-1]


def load_csv(path: str) -> list[DimRow]:
    rows: list[DimRow] = []
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            n_val = _i(raw.get("n"))
            d_val = _i(raw.get("d"))
            if n_val is None or d_val is None:
                continue
            rows.append(
                DimRow(
                    suite=(raw.get("suite") or "").strip(),
                    geometry=(raw.get("geometry") or "uniform").strip(),
                    noise_type=(raw.get("noise_type") or "clean").strip(),
                    n=n_val,
                    d=d_val,
                    p=_i(raw.get("p")) or 2,
                    delta=_f(raw.get("delta")) or 0.1,
                    k=_f(raw.get("k")) or 1.0,
                    trial=_i(raw.get("trial")) or 0,
                    dist_mean=_f(raw.get("dist_mean")),
                    dist_cv=_f(raw.get("dist_cv")),
                    clean_w_hat=_f(raw.get("clean_w_hat")),
                    full_wp=_f(raw.get("full_wp")),
                    recovery_err=_f(raw.get("recovery_err")),
                    solver=_norm_solver(raw.get("method") or "unknown"),
                    status=(raw.get("status") or "OK").strip(),
                    w_hat=_f(raw.get("w_hat")),
                    wall_s=_f(raw.get("wall_s")),
                    java_s=_f(raw.get("java_s")),
                    guesses=_i(raw.get("guesses")),
                    pruned_pct=_f(raw.get("pruned_pct")),
                    gt_iters=_i(raw.get("gt_iters")),
                    jvm_mb=_f(raw.get("jvm_mb")),
                )
            )
    if not rows:
        raise ValueError(f"No valid rows in {path}")
    return rows


def write_summary_tables(rows: list[DimRow], md_path: str, tex_path: str) -> str:
    grouped: dict[tuple, list[DimRow]] = defaultdict(list)
    for r in rows:
        grouped[(r.geometry, r.noise_type, r.n, r.p, r.d, r.solver)].append(r)

    md_lines = [
        "# Dimension ($d$) Scaling Summary",
        "",
        "| Geometry | Regime | $n$ | $p$ | $d$ | Solver | Status | Wall (s) | $\\hat{w}$ | Full $W_p$ | Rec. Err | Prune % | Dist CV |",
        "|:---|:---|---:|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Dimension Scaling Behavior Across Ambient Dimension $d$}",
        r"\label{tab:dimension_scaling}",
        r"\begin{tabular}{llrrrllrrrr}",
        r"\toprule",
        r"Geometry & Regime & $n$ & $p$ & $d$ & Solver & Wall (s) & $\hat{w}$ & Rec. Err & Prune \% & CV \\",
        r"\midrule",
    ]

    for key in sorted(grouped.keys()):
        geom, noise, n_val, p_val, d_val, solver = key
        items = grouped[key]
        ok = [it for it in items if it.status == "OK" and it.wall_s is not None]
        status_str = "OK" if len(ok) == len(items) else f"{len(ok)}/{len(items)} OK"

        wall_m = float(np.mean([it.wall_s for it in ok])) if ok else None
        w_m = float(np.mean([it.w_hat for it in ok if it.w_hat is not None])) if ok else None
        fwp_vals = [it.full_wp for it in ok if it.full_wp is not None]
        fwp_m = float(np.mean(fwp_vals)) if fwp_vals else None
        rec_vals = [it.recovery_err for it in ok if it.recovery_err is not None]
        rec_m = float(np.mean(rec_vals)) if rec_vals else None
        pr_m = float(np.mean([it.pruned_pct for it in ok if it.pruned_pct is not None])) if ok else None
        cv_m = float(np.mean([it.dist_cv for it in items if it.dist_cv is not None]))

        w_s = f"{wall_m:.4f}" if wall_m is not None else "-"
        wh_s = f"{w_m:.4f}" if w_m is not None else "-"
        fwp_s = f"{fwp_m:.4f}" if fwp_m is not None else "-"
        rec_s = f"{rec_m:.4f}" if rec_m is not None else "-"
        pr_s = f"{pr_m:.1f}%" if pr_m is not None else "-"

        md_lines.append(
            f"| {geom} | {noise} | {n_val} | {p_val} | {d_val} | `{solver}` | {status_str} | "
            f"{w_s} | {wh_s} | {fwp_s} | {rec_s} | {pr_s} | {cv_m:.3f} |"
        )
        tex_lines.append(
            f"{geom.replace('_', r'\_')} & {noise.replace('_', r'\_')} & {n_val} & {p_val} & {d_val} & "
            f"\\texttt{{{solver}}} & {w_s} & {wh_s} & {rec_s} & {pr_s.replace('%', r'\%')} & {cv_m:.3f} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    md_text = "\n".join(md_lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    return md_text


def plot_ambient_suite(rows: list[DimRow], figures_dir: str, stem: str) -> None:
    n_vals = sorted({r.n for r in rows})
    p_vals = sorted({r.p for r in rows})
    styles = {
        "RPW-Pruned": {"color": "#2ca02c", "marker": "^", "ls": "-"},
        "RPW-fixed": {"color": "#d95f02", "marker": "s", "ls": "--"},
        "RPW-LMR": {"color": "#1f77b4", "marker": "o", "ls": ":"},
    }

    for n_val in n_vals:
        for p_val in p_vals:
            sub = [r for r in rows if r.n == n_val and r.p == p_val]
            if not sub:
                continue
            d_vals = sorted({r.d for r in sub})

            fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), constrained_layout=True)

            for solver, st in styles.items():
                pts_d, pts_t, pts_err = [], [], []
                for d_v in d_vals:
                    ok = [r.wall_s for r in sub if r.d == d_v and r.solver == solver and r.status == "OK" and r.wall_s is not None]
                    if ok:
                        pts_d.append(d_v)
                        pts_t.append(float(np.mean(ok)))
                        pts_err.append(float(np.std(ok)))
                if pts_d:
                    axes[0].errorbar(pts_d, pts_t, yerr=pts_err, label=solver,
                                     color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=2.0, capsize=3)
            axes[0].set_xscale("log", base=2)
            axes[0].set_yscale("log")
            axes[0].set_xlabel("Ambient Dimension $d$ (log$_2$)")
            axes[0].set_ylabel("Wallclock Time (s, log)")
            axes[0].set_title("Runtime vs. Ambient Dimension")
            axes[0].legend()

            w_means = [float(np.mean([r.w_hat for r in sub if r.d == d_v and r.solver == "RPW-Pruned" and r.w_hat is not None])) for d_v in d_vals]
            cv_means = [float(np.mean([r.dist_cv for r in sub if r.d == d_v and r.dist_cv is not None])) for d_v in d_vals]
            ax2_r = axes[1].twinx()
            l1 = axes[1].plot(d_vals, w_means, color="#9467bd", marker="D", linewidth=2.0, label="$\\hat{w}$ (Empirical Inflation)")
            l2 = ax2_r.plot(d_vals, cv_means, color="#7f7f7f", marker="x", linestyle="--", linewidth=1.8, label="Distance CV ($\\sigma/\\mu$)")
            axes[1].set_xscale("log", base=2)
            axes[1].set_xlabel("Ambient Dimension $d$ (log$_2$)")
            axes[1].set_ylabel("Estimated $\\hat{w}$", color="#9467bd")
            ax2_r.set_ylabel("Pairwise Distance CV", color="#555555")
            axes[1].set_title("Measure Convergence & Concentration")
            lines = l1 + l2
            axes[1].legend(lines, [l.get_label() for l in lines], loc="center right")

            pr_means = [float(np.mean([r.pruned_pct for r in sub if r.d == d_v and r.solver == "RPW-Pruned" and r.pruned_pct is not None])) for d_v in d_vals]
            axes[2].plot(d_vals, pr_means, color="#2ca02c", marker="^", linewidth=2.2)
            axes[2].set_xscale("log", base=2)
            axes[2].set_ylim(-5, 105)
            axes[2].set_xlabel("Ambient Dimension $d$ (log$_2$)")
            axes[2].set_ylabel("Pruned Bipartite Edges (%)")
            axes[2].set_title("Lossless Pruning Collapse in High $d$")

            fig.suptitle(f"Ambient Dimension Scaling on Uniform $[0,1]^d$ ($n={n_val}, p={p_val}$)", fontsize=13, fontweight="bold")
            out_png = os.path.join(figures_dir, f"{stem}_n{n_val}_p{p_val}.png")
            fig.savefig(out_png, dpi=300)
            plt.close(fig)
            print(f"Saved figure: {out_png}")


def plot_intrinsic_suite(rows: list[DimRow], figures_dir: str, stem: str) -> None:
    sub = [r for r in rows if r.geometry in {"uniform", "structured_fraction", "embedded_manifold"} and r.solver == "RPW-Pruned"]
    if not sub:
        return
    d_vals = sorted({r.d for r in sub})
    geom_styles = {
        "uniform": {"label": "Isotropic Uniform $[0,1]^d$", "color": "#d95f02", "marker": "o", "ls": "-"},
        "structured_fraction": {"label": "Structured Fraction ($r=1/4$)", "color": "#1f77b4", "marker": "s", "ls": "--"},
        "embedded_manifold": {"label": "2D Manifold Embedded in $\\mathbb{R}^d$", "color": "#2ca02c", "marker": "^", "ls": "-."},
    }

    has_digits = any(r.geometry == "digits_real" for r in rows)
    ncols = 3 if has_digits else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 4.4), constrained_layout=True)

    for geom, st in geom_styles.items():
        t_m = [float(np.mean([r.wall_s for r in sub if r.geometry == geom and r.d == d_v and r.wall_s is not None])) for d_v in d_vals]
        p_m = [float(np.mean([r.pruned_pct for r in sub if r.geometry == geom and r.d == d_v and r.pruned_pct is not None])) for d_v in d_vals]
        axes[0].plot(d_vals, t_m, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=2.0)
        axes[1].plot(d_vals, p_m, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], linewidth=2.0)

    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Ambient Dimension $d$ (log$_2$)")
    axes[0].set_ylabel("RPW-Pruned Wallclock (s, log)")
    axes[0].set_title("Runtime: Isotropic vs. Structured High-$d$")
    axes[0].legend(fontsize=8.5)

    axes[1].set_xscale("log", base=2)
    axes[1].set_ylim(-5, 105)
    axes[1].set_xlabel("Ambient Dimension $d$ (log$_2$)")
    axes[1].set_ylabel("Pruned Bipartite Edges (%)")
    axes[1].set_title("Edge Pruning Retained on Structured Data")
    axes[1].legend(fontsize=8.5)

    if has_digits:
        dig_rows = [r for r in rows if r.geometry == "digits_real" and r.solver == "RPW-Pruned"]
        uni_rows = [r for r in rows if r.geometry == "uniform_matched_n" and r.solver == "RPW-Pruned"]
        metrics = ["$\\hat{w}$", "Dist CV", "Wall (s)"]
        dig_vals = [
            float(np.mean([r.w_hat for r in dig_rows if r.w_hat is not None])),
            float(np.mean([r.dist_cv for r in dig_rows if r.dist_cv is not None])),
            float(np.mean([r.wall_s for r in dig_rows if r.wall_s is not None])),
        ]
        uni_vals = [
            float(np.mean([r.w_hat for r in uni_rows if r.w_hat is not None])),
            float(np.mean([r.dist_cv for r in uni_rows if r.dist_cv is not None])),
            float(np.mean([r.wall_s for r in uni_rows if r.wall_s is not None])),
        ]
        x = np.arange(len(metrics))
        w_bar = 0.35
        axes[2].bar(x - w_bar / 2, dig_vals, width=w_bar, color="#2ca02c", label="Real Digits ($d=64$)")
        axes[2].bar(x + w_bar / 2, uni_vals, width=w_bar, color="#d95f02", label="Uniform ($d=64$)")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(metrics)
        axes[2].set_title("Real Digits vs. Uniform ($d=64, n=175$)")
        axes[2].legend(fontsize=8.5)

    fig.suptitle("Intrinsic Structure vs. Ambient Dimension ($p=2$)", fontsize=13, fontweight="bold")
    out_png = os.path.join(figures_dir, f"{stem}_intrinsic_vs_ambient.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def plot_noise_suite(rows: list[DimRow], figures_dir: str, stem: str) -> None:
    sub = [r for r in rows if r.solver == "RPW-Pruned"]
    if not sub:
        return
    geoms = ["embedded_manifold", "uniform"]
    d_vals = sorted({r.d for r in sub})

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    for idx, geom in enumerate(geoms):
        ax = axes[idx]
        for ntype, color, marker, ls, label in [
            ("clean", "#1f77b4", "o", "-", "Clean Baseline (RPW)"),
            ("outlier_10pct", "#2ca02c", "^", "-", "10% Outliers (RPW)"),
            ("dense_static", "#d95f02", "s", "--", "Dense Static (RPW)"),
        ]:
            vals = [
                float(np.mean([r.w_hat for r in sub if r.geometry == geom and r.noise_type == ntype and r.d == d_v and r.w_hat is not None]))
                for d_v in d_vals
            ]
            ax.plot(d_vals, vals, color=color, marker=marker, linestyle=ls, linewidth=2.0, label=label)

        fwp_out = [
            float(np.mean([r.full_wp for r in sub if r.geometry == geom and r.noise_type == "outlier_10pct" and r.d == d_v and r.full_wp is not None]))
            for d_v in d_vals
        ]
        ax.plot(d_vals, fwp_out, color="#7f7f7f", marker="x", linestyle=":", linewidth=2.0, label="10% Outliers (Full $W_p$, $\\epsilon=0$)")

        ax.set_xscale("log", base=2)
        ax.set_ylim(0.0, 0.48)
        ax.set_xlabel("Ambient Dimension $d$ (log$_2$)")
        ax.set_ylabel("Distance Estimate ($\\hat{w}$ or $W_p$)")
        title_geom = "2D Embedded Manifold in $\\mathbb{R}^d$" if geom == "embedded_manifold" else "Isotropic Uniform $[0,1]^d$"
        ax.set_title(title_geom)
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("Noise Filtering Across Dimensions: RPW vs. Full Wasserstein $W_p$ ($k=0.65$)", fontsize=13, fontweight="bold")
    out_png = os.path.join(figures_dir, f"{stem}_noise_robustness.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dimension-scaling results and generate tables.")
    parser.add_argument("--input", type=str, default=None, help="Path to exp_dimension_scaling_*.csv")
    parser.add_argument("--figures-dir", type=str, default=None, help="Output directory for plots")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(repo_root, "results")
    csv_path = args.input or find_latest_csv(results_dir)
    csv_parent = os.path.dirname(os.path.abspath(csv_path))
    figures_dir = args.figures_dir or os.path.join(csv_parent, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    md_path = os.path.join(csv_parent, f"{stem}_table.md")
    tex_path = os.path.join(csv_parent, f"{stem}_table.tex")

    rows = load_csv(csv_path)
    md_text = write_summary_tables(rows, md_path, tex_path)

    suite_tag = rows[0].suite if rows else ""
    if "Ambient" in suite_tag:
        plot_ambient_suite(rows, figures_dir, stem)
    elif "Intrinsic" in suite_tag:
        plot_intrinsic_suite(rows, figures_dir, stem)
    elif "Noise" in suite_tag:
        plot_noise_suite(rows, figures_dir, stem)
    else:
        plot_ambient_suite(rows, figures_dir, stem)
        plot_intrinsic_suite(rows, figures_dir, stem)
        plot_noise_suite(rows, figures_dir, stem)

    print(f"Saved Markdown table: {md_path}")
    print(f"Saved LaTeX table   : {tex_path}")


if __name__ == "__main__":
    main()
