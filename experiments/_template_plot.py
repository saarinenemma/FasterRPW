"""
================================================================================
FILE: experiments/_template_plot.py
PURPOSE:
  Canonical boilerplate template for publication plot scripts in experiments/.
  Enforces headless Agg rendering, deterministic output filenames in
  results/plots/ (overwriting prior runs so the web portal never accumulates
  duplicate assets), and CLI flags (--csv, --out).

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - experiments/exp_<topic>.py (CSV output schema)

REFERENCED BY (Internal files that import/call/reference this file):
  - CONTRIBUTING.md
  - tests/test_experiments_smoke.py

ENTRY POINT / MAIN API:
  main() -> CLI: python -u experiments/plot_<topic>.py [--csv PATH] [--out PATH]

POST-CREATION DOCUMENTATION & LISTENER CHECKLIST:
  1. Deterministic Output: Default --out MUST be a fixed filename under
     results/plots/fig_<topic>.png (never timestamped) so re-runs overwrite.
  2. Bidirectional Headers: Add this file to REFERENCED BY in exp_<topic>.py
     and any local/arc runner scripts that invoke it.
  3. Smoke Listener: Register a smoke call in tests/test_experiments_smoke.py
     and run python -u tests/test_experiments_smoke.py.
  4. Web Portal: Add/update the figure caption in web/src/data/portalContent.json.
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


def find_latest_csv(pattern="results/exp_<topic>_*.csv"):
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not files:
        raise FileNotFoundError(f"No CSV matching {pattern} found.")
    return files[-1]


def main():
    parser = argparse.ArgumentParser(description="Render deterministic publication figure.")
    parser.add_argument("--csv", default=None, help="Input benchmark CSV path (defaults to latest).")
    parser.add_argument("--out", default="results/plots/fig_<topic>.png", help="Deterministic output PNG path.")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "OK"].copy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=220)
    # Render panels here...
    ax.grid(True, ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} from {csv_path}")


if __name__ == "__main__":
    main()
