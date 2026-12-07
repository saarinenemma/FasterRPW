"""
================================================================================
FILE: experiments/plot_transport_visuals.py
PURPOSE:
  Generates qualitative and geometric visual demonstrations of Faster-RPW using exact sparse transport plans (return_plan=True):
    1. MNIST digit-to-digit partial morphing & unmatched stroke/noise highlighting.
    2. "Snow" outlier noise filtering comparing Robust Partial Wasserstein (RPW_2) vs. standard full Wasserstein (W_2).
    3. Pruned vs. complete bipartite graph visualization showing edge elimination in RPW_Pruned.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/faster_rpw/__init__.py
  - src/faster_rpw/solver.py
  - experiments/benchmark_extended_suites.py

REFERENCED BY (Internal files that import/call/reference this file):
  - None (top-level visualization CLI entry point)

  - experiments/plot_all.py

ENTRY POINT / MAIN API:
  main() -> CLI args: --out-dir (default: results/plots), --heap (default: -Xmx4g), --seed (default: 42), --gif (optional animated GIF export).
================================================================================
"""

import argparse
import os
import sys
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import faster_rpw
from faster_rpw.solver import RPW_ICML, RPW_Pruned


def _load_mnist_pair(seed=42):
    """Load two real MNIST digits (e.g. '3' and '8') or fallback to synthetic stroked digits."""
    try:
        from experiments.benchmark_extended_suites import _ensure_mnist_arrays
        imgs, labels = _ensure_mnist_arrays(os.path.join(REPO_ROOT, "data", "mnist"))
        idx_a = np.where(labels == 3)[0][4]
        idx_b = np.where(labels == 8)[0][7]
        return imgs[idx_a].reshape(28, 28), imgs[idx_b].reshape(28, 28), "MNIST '3'", "MNIST '8'"
    except Exception:
        img_a = np.zeros((28, 28), dtype=np.float64)
        img_b = np.zeros((28, 28), dtype=np.float64)
        t = np.linspace(-0.75 * np.pi, 0.75 * np.pi, 180)
        for r_off, c_off in [(8, 13), (19, 13)]:
            rr = np.clip(np.round(r_off + 5.0 * np.sin(t)).astype(int), 2, 25)
            cc = np.clip(np.round(c_off + 5.5 * np.cos(t)).astype(int), 2, 25)
            img_a[rr, cc] = 1.0
        t2 = np.linspace(0, 2 * np.pi, 220)
        for r_off, c_off in [(8, 14), (19, 14)]:
            rr = np.clip(np.round(r_off + 5.0 * np.sin(t2)).astype(int), 2, 25)
            cc = np.clip(np.round(c_off + 5.5 * np.cos(t2)).astype(int), 2, 25)
            img_b[rr, cc] = 1.0
        return img_a, img_b, "Digit '3'", "Digit '8'"


def _sample_digit_cloud(img, n_pts=220, add_stray_stroke=False, rng=None):
    """Sample n_pts weighted 2D coordinates in [0,1]^2 from a 28x28 grayscale digit image."""
    if rng is None:
        rng = np.random.default_rng(0)
    work = img.astype(np.float64).copy()
    if add_stray_stroke:
        work[2:6, 2:6] = np.maximum(work[2:6, 2:6], 0.95)
    ys, xs = np.nonzero(work > 0.15)
    weights = work[ys, xs]
    probs = weights / np.sum(weights)
    chosen = rng.choice(len(xs), size=n_pts, replace=True, p=probs)
    pts = np.column_stack([
        (xs[chosen] + rng.uniform(-0.35, 0.35, size=n_pts)) / 28.0,
        1.0 - (ys[chosen] + rng.uniform(-0.35, 0.35, size=n_pts)) / 28.0,
    ])
    return np.clip(pts, 0.0, 1.0)


def plot_mnist_morphing(out_dir, seed=42):
    rng = np.random.default_rng(seed)
    img_a, img_b, name_a, name_b = _load_mnist_pair(seed=seed)
    n = 220
    pts_a = _sample_digit_cloud(img_a, n_pts=n, add_stray_stroke=True, rng=rng)
    pts_b = _sample_digit_cloud(img_b, n_pts=n, add_stray_stroke=False, rng=rng)

    X = np.full(n, 1.0 / n)
    Y = np.full(n, 1.0 / n)
    C = cdist(pts_a, pts_b, metric="sqeuclidean")

    w_hat, elapsed_s, plan = RPW_Pruned(n, X, Y, C=C, delta=0.05, k=1.0, p=2, return_plan=True)
    src = plan["src_idx"]
    dst = plan["dst_idx"]
    unmatched_a = plan["unmatched_a"] * n
    unmatched_b = plan["unmatched_b"] * n

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    matched_mask_a = unmatched_a < 0.5
    ax.scatter(pts_a[matched_mask_a, 0], pts_a[matched_mask_a, 1], s=22, c="#1f77b4", alpha=0.85, label="Matched mass")
    if np.any(~matched_mask_a):
        ax.scatter(pts_a[~matched_mask_a, 0], pts_a[~matched_mask_a, 1], s=42, c="#d62728", marker="X", label="Unmatched outlier")
    ax.set_title(f"Source ({name_a} + Stray Smudge)\nUnmatched Mass = {1.0 - plan['total_mass']:.1%}", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")

    ax = axes[1]
    matched_mask_b = unmatched_b < 0.5
    ax.scatter(pts_b[matched_mask_b, 0], pts_b[matched_mask_b, 1], s=22, c="#2ca02c", alpha=0.85, label="Matched target")
    if np.any(~matched_mask_b):
        ax.scatter(pts_b[~matched_mask_b, 0], pts_b[~matched_mask_b, 1], s=42, c="#ff7f0e", marker="X", label="Unmatched target")
    ax.set_title(f"Target ({name_b})\nRPW_2 = {w_hat:.4f} ({elapsed_s*1000:.1f} ms)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")

    ax = axes[2]
    ax.scatter(pts_a[:, 0], pts_a[:, 1], s=14, c="#1f77b4", alpha=0.45)
    ax.scatter(pts_b[:, 0], pts_b[:, 1], s=14, c="#2ca02c", alpha=0.45)
    segs = np.stack([pts_a[src], pts_b[dst]], axis=1)
    edge_dists = np.linalg.norm(pts_a[src] - pts_b[dst], axis=1)
    lc = LineCollection(segs, cmap="viridis", array=edge_dists, linewidths=0.9, alpha=0.65)
    ax.add_collection(lc)
    ax.set_title(f"Partial Transport Plan\n({len(src)} active couplings; {plan['pruned_pct']:.1f}% pruned)", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")

    ax = axes[3]
    for t_val, col, lbl in [(0.0, "#1f77b4", "t = 0.0 (Source)"), (0.5, "#9467bd", "t = 0.5 (Midpoint)"), (1.0, "#2ca02c", "t = 1.0 (Target)")]:
        interp = (1.0 - t_val) * pts_a[src] + t_val * pts_b[dst]
        ax.scatter(interp[:, 0], interp[:, 1], s=14, c=col, alpha=0.75, label=lbl)
    ax.set_title("McCann Displacement Morphing\n(Matched Support Only)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")

    for a in axes:
        a.set_xticks([])
        a.set_yticks([])

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_vis1_mnist_morphing.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_snow_denoising(out_dir, seed=42):
    rng = np.random.default_rng(seed + 10)
    n_clean = 170
    n_snow = 30
    n = n_clean + n_snow

    theta_a = np.linspace(0.15 * np.pi, 1.15 * np.pi, n_clean)
    clean_a = np.column_stack([0.45 + 0.28 * np.cos(theta_a), 0.50 + 0.28 * np.sin(theta_a)]) + rng.normal(0, 0.012, (n_clean, 2))
    snow_a = rng.uniform(0.03, 0.97, size=(n_snow, 2))
    pts_a = np.vstack([clean_a, snow_a])

    theta_b = np.linspace(0.20 * np.pi, 1.20 * np.pi, n)
    pts_b = np.column_stack([0.52 + 0.28 * np.cos(theta_b), 0.46 + 0.28 * np.sin(theta_b)]) + rng.normal(0, 0.012, (n, 2))

    X = np.full(n, 1.0 / n)
    Y = np.full(n, 1.0 / n)
    C = cdist(pts_a, pts_b, metric="sqeuclidean")

    w_rpw, _, plan_rpw = RPW_Pruned(n, X, Y, C=C, delta=0.05, k=0.45, p=2, return_plan=True)
    w_full, _, plan_full = RPW_ICML(n, X, Y, C=C, delta=0.05, k=5.0, p=2, return_plan=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    for ax, title, plan, is_rpw in [
        (axes[0], f"Standard Wasserstein (Full Transport)\nForced to match 15% \"snow\" outliers (Matched = {plan_full['total_mass']:.1%})", plan_full, False),
        (axes[1], f"Robust Partial Wasserstein (RPW_2)\nRejects snow outliers cleanly (Matched = {plan_rpw['total_mass']:.1%}, RPW={w_rpw:.3f})", plan_rpw, True),
    ]:
        src, dst = plan["src_idx"], plan["dst_idx"]
        segs = np.stack([pts_a[src], pts_b[dst]], axis=1)
        lc = LineCollection(segs, colors="#7f7f7f" if not is_rpw else "#1f77b4", linewidths=0.85, alpha=0.55)
        ax.add_collection(lc)

        unmatched = plan["unmatched_a"] * n > 0.5
        ax.scatter(pts_b[:, 0], pts_b[:, 1], s=20, c="#2ca02c", alpha=0.75, label="Clean target manifold")
        ax.scatter(pts_a[~unmatched, 0], pts_a[~unmatched, 1], s=22, c="#1f77b4", alpha=0.85, label="Matched source points")
        if np.any(unmatched):
            ax.scatter(pts_a[unmatched, 0], pts_a[unmatched, 1], s=55, c="#d62728", marker="X", zorder=5, label="Rejected \"snow\" outliers")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=8, frameon=True)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_vis2_snow_denoising.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_pruned_bipartite_graph(out_dir, seed=42):
    rng = np.random.default_rng(seed + 20)
    n = 60
    t = np.linspace(0.08, 0.92, n)
    pts_a = np.column_stack([t, np.full(n, 0.78)])
    pts_b = np.column_stack([np.clip(t + rng.normal(0, 0.025, n), 0.02, 0.98), np.full(n, 0.22)])

    X = np.full(n, 1.0 / n)
    Y = np.full(n, 1.0 / n)
    C_1d = np.abs(pts_a[:, [0]] - pts_b[:, [0]].T) ** 2

    w_hat, _, plan = RPW_Pruned(n, X, Y, C=C_1d, delta=0.05, k=1.0, p=2, return_plan=True)
    g_opt = (plan["best_guess"] / 1.0) ** 2
    surv_i, surv_j = np.nonzero(C_1d <= float(n) * g_opt)
    all_i, all_j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    all_i, all_j = all_i.ravel(), all_j.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    segs_all = np.stack([pts_a[all_i], pts_b[all_j]], axis=1)
    ax.add_collection(LineCollection(segs_all, colors="#bbbbbb", linewidths=0.35, alpha=0.28))
    ax.scatter(pts_a[:, 0], pts_a[:, 1], s=26, c="#1f77b4", zorder=4, label="Source nodes A")
    ax.scatter(pts_b[:, 0], pts_b[:, 1], s=26, c="#2ca02c", zorder=4, label="Target nodes B")
    ax.set_title(f"Complete Bipartite Graph (RPW_ICML_Fixed)\n{n*n:,} candidate edges passed to Gabow-Tarjan", fontsize=10, fontweight="bold")
    ax.set_ylim(0.08, 0.92)
    ax.set_xlim(0.0, 1.0)
    ax.set_yticks([0.22, 0.78])
    ax.set_yticklabels(["Target B", "Source A"])

    ax = axes[1]
    segs_surv = np.stack([pts_a[surv_i], pts_b[surv_j]], axis=1)
    ax.add_collection(LineCollection(segs_surv, colors="#9ecae1", linewidths=0.75, alpha=0.55, label=f"Surviving edges ({len(surv_i)}/{n*n})"))
    segs_opt = np.stack([pts_a[plan["src_idx"]], pts_b[plan["dst_idx"]]], axis=1)
    ax.add_collection(LineCollection(segs_opt, colors="#d62728", linewidths=1.5, alpha=0.9, label="Optimal partial matching"))
    ax.scatter(pts_a[:, 0], pts_a[:, 1], s=26, c="#1f77b4", zorder=4)
    ax.scatter(pts_b[:, 0], pts_b[:, 1], s=26, c="#2ca02c", zorder=4)
    pruned_pct = 100.0 * (1.0 - len(surv_i) / float(n * n))
    ax.set_title(f"Feasibility-Pruned Bipartite Graph (RPW_Pruned)\n{pruned_pct:.1f}% edges pruned; exact optimum preserved (RPW={w_hat:.4f})", fontsize=10, fontweight="bold")
    ax.set_ylim(0.08, 0.92)
    ax.set_xlim(0.0, 1.0)
    ax.set_yticks([0.22, 0.78])
    ax.set_yticklabels(["Target B", "Source A"])
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_vis3_pruned_bipartite_graph.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")



def export_morphing_gif(out_dir, seed=42):
    """Render animated GIFs of (1) partial transport morphing with edge lines and (2) step-by-step Gabow-Tarjan augmenting paths."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    rng = np.random.default_rng(seed)
    img_a, img_b, name_a, name_b = _load_mnist_pair(seed=seed)
    n = 180
    pts_a = _sample_digit_cloud(img_a, n_pts=n, add_stray_stroke=True, rng=rng)
    pts_b = _sample_digit_cloud(img_b, n_pts=n, add_stray_stroke=False, rng=rng)

    X = np.full(n, 1.0 / n)
    Y = np.full(n, 1.0 / n)
    C = cdist(pts_a, pts_b, metric="sqeuclidean")
    w_hat, _, plan = RPW_Pruned(n, X, Y, C=C, delta=0.05, k=1.0, p=2, return_plan=True)

    src = plan["src_idx"]
    dst = plan["dst_idx"]
    masses = plan["mass"]
    unmatched_a = plan["unmatched_a"] * n
    outlier_mask = unmatched_a >= 0.5
    outliers = pts_a[outlier_mask]

    # --- GIF 1: Clean point-cloud morphing (no edge lines) ---
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")

    ax.scatter(pts_b[:, 0], pts_b[:, 1], s=16, c="#2ca02c", alpha=0.25, zorder=1, label=f"Target ({name_b})")
    scat_flow = ax.scatter(pts_a[src, 0], pts_a[src, 1], s=24, c="#1f77b4", alpha=0.88, zorder=2, label="Transported mass")
    scat_out = ax.scatter(outliers[:, 0], outliers[:, 1], s=44, c="#d62728", marker="X", alpha=0.9, zorder=3, label="Rejected outliers")
    title = ax.set_title(f"{name_a} -> {name_b} RPW_2 Plan (t=0.00, RPW_2={w_hat:.4f})", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    ts = np.concatenate([np.linspace(0.0, 1.0, 20), np.ones(8)])

    def update(frame_idx):
        t = ts[frame_idx]
        pos = (1.0 - t) * pts_a[src] + t * pts_b[dst]
        scat_flow.set_offsets(pos)
        scat_out.set_alpha(max(0.15, 0.9 * (1.0 - 0.8 * t)))
        title.set_text(f"{name_a} -> {name_b} RPW_2 Plan (t={t:.2f}, RPW_2={w_hat:.4f})")
        return scat_flow, scat_out, title

    anim = FuncAnimation(fig, update, frames=len(ts), interval=90, blit=False)
    gif_path = os.path.join(out_dir, "fig_vis1_mnist_morphing.gif")
    anim.save(gif_path, writer=PillowWriter(fps=12))
    plt.close(fig)
    print(f"Saved {gif_path}")

    # --- GIF 2: Step-by-step Gabow-Tarjan augmenting path trajectory ---
    ap_history = plan.get("ap_history", [])
    if not ap_history:
        return

    total_steps = len(ap_history)
    stride = max(1, total_steps // 65)
    frame_steps = list(range(0, total_steps, stride))
    if frame_steps[-1] != total_steps - 1:
        frame_steps.append(total_steps - 1)
    frame_steps.extend([total_steps - 1] * 6)

    flow_mat = np.zeros((n, n), dtype=np.float64)
    snapshots = {}
    running_mass = 0.0
    sample_set = set(frame_steps)

    for step_idx, (step_mass, path_nodes) in enumerate(ap_history):
        fwd_segs = []
        bwd_segs = []
        for j in range(len(path_nodes) - 1):
            u = int(path_nodes[j])
            v = int(path_nodes[j + 1])
            if u >= n:
                flow_mat[u - n, v] = max(0.0, flow_mat[u - n, v] - step_mass)
                bwd_segs.append([pts_a[u - n], pts_b[v]])
            else:
                flow_mat[v - n, u] += step_mass
                fwd_segs.append([pts_a[v - n], pts_b[u]])
        running_mass += step_mass
        if step_idx in sample_set:
            ai, bj = np.nonzero(flow_mat > 1e-12)
            active_segs = np.stack([pts_a[ai], pts_b[bj]], axis=1) if len(ai) > 0 else np.empty((0, 2, 2))
            snapshots[step_idx] = (
                active_segs,
                np.asarray(fwd_segs, dtype=np.float64).reshape(-1, 2, 2),
                np.asarray(bwd_segs, dtype=np.float64).reshape(-1, 2, 2),
                running_mass,
                len(path_nodes) - 1,
            )

    fig2, ax2 = plt.subplots(figsize=(5.4, 5.4), dpi=130)
    fig2.patch.set_facecolor("white")
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(-0.04, 1.04)
    ax2.set_aspect("equal")

    ax2.scatter(pts_a[:, 0], pts_a[:, 1], s=18, c="#1f77b4", alpha=0.55, zorder=2, label=f"Source ({name_a})")
    ax2.scatter(pts_b[:, 0], pts_b[:, 1], s=18, c="#2ca02c", alpha=0.35, zorder=2, label=f"Target ({name_b})")

    lc_active = LineCollection(np.empty((0, 2, 2)), colors="#6baed6", linewidths=0.95, alpha=0.45, zorder=3, label="Active plan edges")
    lc_fwd = LineCollection(np.empty((0, 2, 2)), colors="#2ca02c", linewidths=2.2, alpha=0.95, zorder=5, label="AP forward (+flow)")
    lc_bwd = LineCollection(np.empty((0, 2, 2)), colors="#ff7f0e", linewidths=2.2, linestyles="dashed", alpha=0.95, zorder=6, label="AP backward (reroute)")
    ax2.add_collection(lc_active)
    ax2.add_collection(lc_fwd)
    ax2.add_collection(lc_bwd)

    title2 = ax2.set_title("", fontsize=9.0, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True)

    def update_ap(f_idx):
        s_idx = frame_steps[f_idx]
        active_segs, fwd_segs, bwd_segs, r_mass, path_len = snapshots[s_idx]
        lc_active.set_segments(active_segs)
        lc_fwd.set_segments(fwd_segs)
        lc_bwd.set_segments(bwd_segs)
        title2.set_text(
            f"Gabow-Tarjan AP {s_idx + 1}/{total_steps} (len={path_len}) | Mass={r_mass:.1%} / {plan['total_mass']:.1%}"
        )
        return lc_active, lc_fwd, lc_bwd, title2

    anim2 = FuncAnimation(fig2, update_ap, frames=len(frame_steps), interval=130, blit=False)
    ap_gif_path = os.path.join(out_dir, "fig_vis1_augmentations.gif")
    anim2.save(ap_gif_path, writer=PillowWriter(fps=8))
    plt.close(fig2)
    print(f"Saved {ap_gif_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate RPW transport-plan visual demonstrations.")
    parser.add_argument("--out-dir", default=os.path.join("results", "plots"), help="Output directory for figures.")
    parser.add_argument("--heap", default=os.environ.get("JVM_HEAP", "-Xmx4g"), help="JVM heap size flag.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--gif", action="store_true", help="Also export animated partial-transport morphing GIF.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    faster_rpw.ensure_jvm(args.heap)

    plot_mnist_morphing(args.out_dir, seed=args.seed)
    plot_snow_denoising(args.out_dir, seed=args.seed)
    plot_pruned_bipartite_graph(args.out_dir, seed=args.seed)
    if args.gif:
        export_morphing_gif(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
