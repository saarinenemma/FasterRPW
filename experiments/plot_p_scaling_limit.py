"""
experiments/plot_p_scaling_limit.py

Generates publication-ready wallclock comparison plots (RPW-LMR vs. RPW-fixed)
across increasing power p for each value of n, saving figures into
`results/figures/` and Markdown/LaTeX summary tables into `results/`.

Schema expected from `exp_p_scaling_limit.py`:
    n,d,delta,p,trial,method,status,w_hat,wall_s,java_s,guesses,gt_iters,ap_len,jvm_mb,rss_mb

Usage:
    python experiments/plot_p_scaling_limit.py --input results/exp_p_scaling_limit_2026-12-04-21-19.csv
    python experiments/plot_p_scaling_limit.py  # Auto-selects latest exp_p_scaling_limit_*.csv in results/
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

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
class PScalingRow:
    n: int
    d: int
    delta: float
    p: float
    trial: int
    raw_method: str
    solver: str
    status: str
    w_hat: float | None
    wall_s: float | None
    java_s: float | None
    guesses: int | None
    gt_iters: int | None
    ap_len: int | None
    jvm_mb: float | None


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in {"nan", "none", "null", "na", "inf", "-inf", "overflow", "error"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_int(val: str | None) -> int | None:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def _normalize_solver_name(raw_name: str) -> str:
    low = raw_name.strip().lower()
    if "lmr" in low:
        return "RPW-LMR"
    if "pub" in low:
        return "RPW-ICML-Pub"
    if "fixed" in low or "icml" in low:
        return "RPW-fixed"
    return raw_name.strip()


def find_latest_csv(results_dir: str) -> str:
    pattern = os.path.join(results_dir, "exp_p_scaling_limit_*.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No files matching {pattern}. Pass --input <path/to/file.csv> explicitly."
        )
    return matches[-1]


def load_p_scaling_csv(csv_path: str) -> list[PScalingRow]:
    rows: list[PScalingRow] = []
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            n_val = _parse_int(raw.get("n"))
            p_val = _parse_float(raw.get("p"))
            if n_val is None or p_val is None:
                continue

            raw_method = (raw.get("method") or "unknown").strip()
            solver = _normalize_solver_name(raw_method)
            status = (raw.get("status") or "OK").strip()

            rows.append(
                PScalingRow(
                    n=n_val,
                    d=_parse_int(raw.get("d")) or 2,
                    delta=_parse_float(raw.get("delta")) or 0.1,
                    p=p_val,
                    trial=_parse_int(raw.get("trial")) or 0,
                    raw_method=raw_method,
                    solver=solver,
                    status=status,
                    w_hat=_parse_float(raw.get("w_hat")),
                    wall_s=_parse_float(raw.get("wall_s")),
                    java_s=_parse_float(raw.get("java_s")),
                    guesses=_parse_int(raw.get("guesses")),
                    gt_iters=_parse_int(raw.get("gt_iters")),
                    ap_len=_parse_int(raw.get("ap_len")),
                    jvm_mb=_parse_float(raw.get("jvm_mb")),
                )
            )
    if not rows:
        raise ValueError(f"No valid rows parsed from {csv_path}")
    return rows


def aggregate_results(rows: list[PScalingRow]) -> dict[tuple[int, float, str], dict[str, Any]]:
    grouped: dict[tuple[int, float, str], list[PScalingRow]] = defaultdict(list)
    for r in rows:
        grouped[(r.n, r.p, r.solver)].append(r)

    # Reference w_hat per (n, p) preferring RPW-LMR then RPW-fixed
    ref_w: dict[tuple[int, float], float] = {}
    for n_val, p_val in sorted({(r.n, r.p) for r in rows}):
        for pref in ("RPW-LMR", "RPW-fixed"):
            vals = [
                r.w_hat
                for r in rows
                if r.n == n_val
                and r.p == p_val
                and r.solver == pref
                and r.status.upper() == "OK"
                and r.w_hat is not None
            ]
            if vals:
                ref_w[(n_val, p_val)] = float(np.median(vals))
                break

    summary: dict[tuple[int, float, str], dict[str, Any]] = {}
    for key, items in sorted(grouped.items()):
        n_val, p_val, solver = key
        total_runs = len(items)
        ok_items = [it for it in items if it.status.upper() == "OK" and it.wall_s is not None]
        fail_items = [it for it in items if it not in ok_items]

        wall_times = [it.wall_s for it in ok_items if it.wall_s is not None]
        java_times = [it.java_s for it in ok_items if it.java_s is not None]
        w_vals = [it.w_hat for it in ok_items if it.w_hat is not None]
        guesses = [it.guesses for it in ok_items if it.guesses is not None]
        gt_iters = [it.gt_iters for it in ok_items if it.gt_iters is not None]
        jvm_mbs = [it.jvm_mb for it in ok_items if it.jvm_mb is not None]

        rel_errs: list[float] = []
        ref_val = ref_w.get((n_val, p_val))
        if ref_val is not None and ref_val > 0:
            for w in w_vals:
                rel_errs.append(abs(w - ref_val) / ref_val)

        if len(ok_items) == total_runs:
            status_label = "OK"
        elif len(ok_items) == 0:
            reasons = sorted({it.status for it in fail_items if it.status})
            status_label = f"FAIL ({'/'.join(reasons)})" if reasons else "FAIL"
        else:
            status_label = f"PARTIAL ({len(ok_items)}/{total_runs})"

        summary[key] = {
            "n": n_val,
            "p": p_val,
            "solver": solver,
            "runs": total_runs,
            "ok_runs": len(ok_items),
            "status": status_label,
            "wall_mean": float(np.mean(wall_times)) if wall_times else None,
            "wall_std": float(np.std(wall_times)) if wall_times else None,
            "java_mean": float(np.mean(java_times)) if java_times else None,
            "w_mean": float(np.mean(w_vals)) if w_vals else None,
            "rel_err_mean": float(np.mean(rel_errs)) if rel_errs else None,
            "guesses_mean": float(np.mean(guesses)) if guesses else None,
            "gt_iters_mean": float(np.mean(gt_iters)) if gt_iters else None,
            "jvm_mb_mean": float(np.mean(jvm_mbs)) if jvm_mbs else None,
        }
    return summary


def write_markdown_table(summary: dict[tuple[int, float, str], dict[str, Any]], out_path: str) -> str:
    lines = [
        "# Exponent ($p$) Scaling Limit Summary",
        "",
        "| $n$ | $p$ | Solver | Status | Wallclock (s) | Java (s) | $\\hat{w}$ | Rel. Err | Guesses | GT Iters | JVM (MB) |",
        "|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(summary.keys(), key=lambda k: (k[0], k[1], k[2])):
        s = summary[key]
        p_str = f"{int(s['p'])}" if float(s["p"]).is_integer() else f"{s['p']:g}"
        wall_str = (
            f"{s['wall_mean']:.4f} +/- {s['wall_std']:.4f}"
            if s["wall_mean"] is not None
            else "-"
        )
        java_str = f"{s['java_mean']:.4f}" if s["java_mean"] is not None else "-"
        w_str = f"{s['w_mean']:.6f}" if s["w_mean"] is not None else "-"
        err_str = f"{s['rel_err_mean']:.2e}" if s["rel_err_mean"] is not None else "-"
        g_str = f"{s['guesses_mean']:.1f}" if s["guesses_mean"] is not None else "-"
        gt_str = f"{s['gt_iters_mean']:.0f}" if s["gt_iters_mean"] is not None else "-"
        mem_str = f"{s['jvm_mb_mean']:.1f}" if s["jvm_mb_mean"] is not None else "-"

        lines.append(
            f"| {s['n']} | {p_str} | `{s['solver']}` | {s['status']} | {wall_str} | {java_str} | {w_str} | {err_str} | {g_str} | {gt_str} | {mem_str} |"
        )

    content = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


def write_latex_table(summary: dict[tuple[int, float, str], dict[str, Any]], out_path: str) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Wallclock Runtime and Numerical Stability Across Increasing Power $p$}",
        r"\label{tab:p_scaling_limit}",
        r"\begin{tabular}{rrllrrrr}",
        r"\toprule",
        r"$n$ & $p$ & Solver & Status & Wallclock (s) & $\hat{w}$ & Guesses & JVM (MB) \\",
        r"\midrule",
    ]
    for key in sorted(summary.keys(), key=lambda k: (k[0], k[1], k[2])):
        s = summary[key]
        p_str = f"{int(s['p'])}" if float(s["p"]).is_integer() else f"{s['p']:g}"
        solver_tex = s["solver"].replace("_", r"\_")
        status_tex = s["status"].replace("_", r"\_")
        t_str = f"{s['wall_mean']:.4f}" if s["wall_mean"] is not None else "---"
        w_str = f"{s['w_mean']:.5f}" if s["w_mean"] is not None else "---"
        g_str = f"{s['guesses_mean']:.1f}" if s["guesses_mean"] is not None else "---"
        m_str = f"{s['jvm_mb_mean']:.1f}" if s["jvm_mb_mean"] is not None else "---"

        lines.append(
            f"{s['n']} & {p_str} & \\texttt{{{solver_tex}}} & {status_tex} & {t_str} & {w_str} & {g_str} & {m_str} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _plot_single_n_wallclock(
    ax: plt.Axes,
    summary: dict[tuple[int, float, str], dict[str, Any]],
    n_val: int,
    target_solvers: list[str],
    show_ylabel: bool = True,
) -> None:
    styles = {
        "RPW-LMR": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
        "RPW-fixed": {"color": "#d95f02", "marker": "s", "linestyle": "--"},
    }

    for solver in target_solvers:
        pts = [
            summary[(n_val, p, solver)]
            for (nn, p, ss) in sorted(summary.keys())
            if nn == n_val and ss == solver
        ]
        if not pts:
            continue

        style = styles.get(solver, {"color": None, "marker": "^", "linestyle": "-."})
        p_ok = [pt["p"] for pt in pts if pt["wall_mean"] is not None]
        t_ok = [pt["wall_mean"] for pt in pts if pt["wall_mean"] is not None]
        t_std = [pt["wall_std"] or 0.0 for pt in pts if pt["wall_mean"] is not None]
        p_fail = [pt["p"] for pt in pts if pt["wall_mean"] is None]

        if p_ok:
            container = ax.errorbar(
                p_ok,
                t_ok,
                yerr=t_std,
                marker=style["marker"],
                linestyle=style["linestyle"],
                color=style["color"],
                linewidth=2.0,
                markersize=6.5,
                capsize=3.5,
                label=solver,
            )
            line_color = container[0].get_color()
            if p_fail:
                ax.scatter(
                    p_fail,
                    [t_ok[-1]] * len(p_fail),
                    marker="x",
                    s=85,
                    linewidths=2.2,
                    color=line_color,
                    zorder=6,
                    label=f"{solver} (fail/overflow)",
                )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Power $p$ (log$_2$ scale)")
    if show_ylabel:
        ax.set_ylabel("Wallclock Time (s, log scale)")
    ax.set_title(f"$n = {n_val}$")
    ax.legend(loc="best", frameon=True)


def build_wallclock_plots(
    summary: dict[tuple[int, float, str], dict[str, Any]],
    figures_dir: str,
    stem: str,
) -> None:
    os.makedirs(figures_dir, exist_ok=True)
    n_values = sorted({k[0] for k in summary.keys()})
    available_solvers = {k[2] for k in summary.keys()}

    target_solvers = [s for s in ["RPW-LMR", "RPW-fixed"] if s in available_solvers]
    if not target_solvers:
        target_solvers = sorted(available_solvers)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    # 1. Side-by-side 1xN multi-panel comparison across all values of n
    ncols = max(1, len(n_values))
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(4.8 * ncols, 4.3),
        sharey=True,
        constrained_layout=True,
    )
    if ncols == 1:
        axes = [axes]

    for idx, n_val in enumerate(n_values):
        _plot_single_n_wallclock(
            axes[idx],
            summary,
            n_val,
            target_solvers,
            show_ylabel=(idx == 0),
        )

    fig.suptitle(
        "Wallclock Runtime Comparison: RPW-LMR vs. RPW-fixed Across Power $p$",
        fontsize=13,
        fontweight="bold",
    )

    combined_png = os.path.join(figures_dir, f"{stem}_wallclock_all_n.png")
    combined_pdf = os.path.join(figures_dir, f"{stem}_wallclock_all_n.pdf")
    fig.savefig(combined_png, dpi=300)
    fig.savefig(combined_pdf)
    plt.close(fig)
    print(f"Saved combined figure: {combined_png}")
    print(f"Saved combined figure: {combined_pdf}")

    # 2. Individual per-n plots
    for n_val in n_values:
        fig_single, ax_single = plt.subplots(1, 1, figsize=(5.6, 4.4), constrained_layout=True)
        _plot_single_n_wallclock(
            ax_single,
            summary,
            n_val,
            target_solvers,
            show_ylabel=True,
        )
        ax_single.set_title(f"Wallclock Runtime vs. $p$ ($n = {n_val}$)")

        single_png = os.path.join(figures_dir, f"{stem}_wallclock_n{n_val}.png")
        single_pdf = os.path.join(figures_dir, f"{stem}_wallclock_n{n_val}.pdf")
        fig_single.savefig(single_png, dpi=300)
        fig_single.savefig(single_pdf)
        plt.close(fig_single)
        print(f"Saved per-n figure   : {single_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot RPW-LMR vs. RPW-fixed wallclock scaling across p for each n."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to exp_p_scaling_limit_*.csv (defaults to newest file in results/).",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=None,
        help="Directory for output figures (defaults to results/figures/).",
    )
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

    rows = load_p_scaling_csv(csv_path)
    summary = aggregate_results(rows)

    md_text = write_markdown_table(summary, md_path)
    write_latex_table(summary, tex_path)
    build_wallclock_plots(summary, figures_dir, stem)

    print(f"Saved Markdown table : {md_path}")
    print(f"Saved LaTeX table    : {tex_path}")
    print("\n--- Summary Table Preview ---")
    print(md_text)


if __name__ == "__main__":
    main()
