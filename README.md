# FasterRPWExpanded

A 64-bit scalable solver and reproducible benchmarking suite for **(p, k)-Relative Partial Wasserstein (RPW)** distance computation, built on a Java/JPype combinatorial min-cost flow backend.

---

## Overview & Key Features

* **Installable Python Package (`src/faster_rpw/`):** Clean `src/` layout installable via `pip install -e .` with `optimaltransport.jar` bundled directly inside the package—no hardcoded working-directory paths or manual `sys.path` modifications required.
* **Automatic JVM & Classpath Bootstrap:** `faster_rpw.ensure_jvm()` automatically locates `JAVA_HOME` or standard JDK installations (`jvm.dll` / `libjvm.so` / `libjli.dylib`), starts the JVM with configurable heap memory (`--heap` or `JVM_HEAP`), and registers the bundled JAR.
* **64-Bit Overflow Protection (`INT64_SAFE_MAX`):** Guards Java cost-scaling arithmetic against 64-bit signed integer overflow when the exponent $p$ is large or pairwise distances approach machine precision limits—eliminating the silent 32-bit integer wrap-around present in legacy implementations at $p \ge 7$.
* **Modular Benchmark & Scaling Suites (`experiments/`):**
  * **ICML Reproduction & Extended Suites (`benchmark_icml_repro.py`):** Evaluates `RPW_ICML` (fixed 64-bit), `RPW_LMR`, `ApproxFixedAlphaPW`, and the unmodified ICML 2025 baseline across exact-oracle, half-space, uniform, adversarial, and 2D MNIST point clouds (`SuiteE_MNIST`).
  * **Exponent Scaling Limit (`exp_p_scaling_limit.py`):** Benchmarks runtime, Gabow–Tarjan iterations, JVM memory, and numerical accuracy across increasing powers $p \in [2, \dots, 10]$.
  * **Dimension Concentration Scaling (`exp_dimension_scaling.py`):** Evaluates solver scaling as ambient dimension $d$ grows.
* **Automated Figure & Table Generation (`plot_p_scaling_limit.py`):** Parses standardized experiment CSVs to produce publication-ready `.png`/`.pdf` figures in `results/figures/` alongside Markdown and LaTeX (`booktabs`) summary tables in `results/`.
* **Overnight Batch Runner (`run_overnight.sh`):** Sequential execution script featuring fail-fast preflight canary checks, unbuffered timestamped logging (`results/logs/`), and per-experiment failure isolation.
* **Immutable Publication Baseline Safeguard:** `ensure_pub_snapshot()` automatically provisions and verifies an isolated Git worktree (`../FasterRPW-pub`) locked to tag `v1.0-icml2025-pub` (`aa7947f`) before running baseline comparisons.

---

## Repository Structure

```text
FasterRPWExpanded/
├── pyproject.toml                   # Package metadata, dependencies, and JAR packaging
├── README.md
├── src/
│   └── faster_rpw/
│       ├── __init__.py              # Public API, get_jar_path(), and ensure_jvm()
│       ├── solver.py                # RPW_ICML, RPW_LMR, find_intersection_point_p
│       ├── utils.py                 # Euclidean distance & cost matrix helpers
│       └── optimaltransport.jar     # Bundled 64-bit Java combinatorial flow solver
├── experiments/
│   ├── benchmark_icml_repro.py      # Multi-suite benchmark runner (Oracle, HalfSpace, Uniform, Adversarial, MNIST)
│   ├── exp_p_scaling_limit.py       # High-p numerical stability & overflow boundary experiment
│   ├── exp_dimension_scaling.py     # Ambient dimension scaling experiment
│   ├── plot_p_scaling_limit.py      # Automated wallclock plots & Markdown/LaTeX tables for p-scaling
│   ├── plot_benchmark_repro.py      # Figure generator for benchmark_icml_repro outputs
│   ├── run_overnight.sh             # Sequential overnight experiment queue with canary checks
│   └── runner.py                    # Legacy single-run helper
├── results/                         # Local CSV outputs, tables, logs/, and figures/ (git-ignored)
└── data/                            # Cached datasets such as MNIST (git-ignored)
```

---

## Installation

### Prerequisites
* **Python:** `>= 3.9` (tested through Python 3.14)
* **Java Development Kit (JDK):** JDK 17+ or JDK 24 (`JAVA_HOME` recommended; standard system JDK paths are also auto-detected)

### Editable Install
From the repository root:

```bash
pip install -e .
```

To include Matplotlib for automated plot generation:

```bash
pip install -e ".[plots]"
```

### Verify Installation
Run a quick check from any directory to verify package imports, bundled JAR discovery, and both solvers:

```bash
python -c "
import numpy as np, faster_rpw
faster_rpw.ensure_jvm('-Xmx4g')
rng = np.random.default_rng(42)
A = rng.uniform(0.0, 0.5, size=(20, 2))
B = rng.uniform(0.5, 1.0, size=(20, 2))
C = faster_rpw.compute_euclidean_distances(A, B, p=2)
w = np.full(20, 1.0 / 20)
print('RPW_ICML:', faster_rpw.RPW_ICML(20, w, w, C, delta=0.1, k=1.0, p=2))
print('RPW_LMR :', faster_rpw.RPW_LMR(20, w, w, C, delta=0.1, k=1.0, p=2))
"
```

---

## Python API Quickstart

```python
import numpy as np
import faster_rpw

# Optional: set JVM heap size prior to first solver call (defaults to JVM_HEAP env var or -Xmx12g)
faster_rpw.ensure_jvm("-Xmx12g")

rng = np.random.default_rng(42)
A = rng.uniform(0.0, 0.5, size=(100, 2))
B = rng.uniform(0.5, 1.0, size=(100, 2))

# Compute normalized p-th power Euclidean cost matrix
C = faster_rpw.compute_euclidean_distances(A, B, p=2)
weights = np.full(100, 1.0 / 100)

# Solve (p, k)-RPW using the 64-bit overflow-safe ICML solver or LMR baseline
w_icml, java_s_icml = faster_rpw.RPW_ICML(100, weights, weights, C, delta=0.1, k=1.0, p=2)
w_lmr, java_s_lmr = faster_rpw.RPW_LMR(100, weights, weights, C, delta=0.1, k=1.0, p=2)

print(f"RPW_ICML: w_hat={w_icml:.6f} (Java time: {java_s_icml:.4f}s)")
print(f"RPW_LMR : w_hat={w_lmr:.6f} (Java time: {java_s_lmr:.4f}s)")
```

---

## Running Experiments

### 1. Multi-Suite Benchmarks (`benchmark_icml_repro.py`)
List all configured suites and aliases:

```bash
python experiments/benchmark_icml_repro.py --list-suites
```

Run one or more suites (note the `--heap=-Xmx12g` equals syntax for `argparse`):

```bash
# Run a single suite (e.g., mnist, adversarial, uniform, halfspace, oracle)
python experiments/benchmark_icml_repro.py --suite mnist --heap=-Xmx12g

# Run multiple specific suites
python experiments/benchmark_icml_repro.py --suite oracle halfspace uniform --heap=-Xmx12g

# Run all suites (omit --suite)
python experiments/benchmark_icml_repro.py --heap=-Xmx12g
```

### 2. Exponent ($p$) & Dimension ($d$) Scaling Experiments
```bash
JVM_HEAP=-Xmx12g python -u experiments/exp_p_scaling_limit.py
JVM_HEAP=-Xmx12g python -u experiments/exp_dimension_scaling.py
```

### 3. Automated Plots & Summary Tables (`plot_p_scaling_limit.py`)
Generate wallclock comparison figures (`results/figures/*.png` and `*.pdf`) and Markdown/LaTeX summary tables (`results/*_table.md` and `*_table.tex`):

```bash
# Auto-select the newest exp_p_scaling_limit_*.csv in results/
python experiments/plot_p_scaling_limit.py

# Or specify an exact CSV file
python experiments/plot_p_scaling_limit.py --input results/exp_p_scaling_limit_2026-12-04-21-19.csv
```

### 4. Overnight Sequential Batch Runner (`run_overnight.sh`)
Runs fail-fast canary checks first, then executes high-risk/new suites followed by long core sweeps with live timestamped logging to `results/logs/`:

```bash
JVM_HEAP=-Xmx12g bash experiments/run_overnight.sh
```

*(Tip on Windows: disable AC sleep before unattended overnight runs via `powercfg /change standby-timeout-ac 0`.)*

---

## Publication Baseline Isolation (`v1.0-icml2025-pub`)

To guarantee exact reproducibility against the original ICML 2025 implementation without risking code drift:
* Commit `aa7947f` is tagged as `v1.0-icml2025-pub`.
* Running `benchmark_icml_repro.py` automatically checks out that tag into a sibling read-only worktree (`../FasterRPW-pub`) via `ensure_pub_snapshot()` and executes the unmodified baseline solver in an isolated subprocess.
