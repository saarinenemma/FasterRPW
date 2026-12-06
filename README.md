# FasterRPWExpanded

A numerically exact, overflow-safe solver and reproducible benchmarking suite for **(p, k)-Relative Partial Wasserstein (RPW)** distance computation, built on a Java/JPype Gabow–Tarjan combinatorial min-cost flow backend with automatic 64-bit `long` $\to$ `BigInteger` fallback and lossless infeasible-edge pruning.

---

## Overview & Key Features

- **Installable Python Package (`src/faster_rpw/`):** Clean `src/` layout installable via `pip install -e .` with `optimaltransport.jar` bundled directly inside the package—no hardcoded working-directory paths or manual `sys.path` modifications required.
- **Automatic JVM & Classpath Bootstrap:** `faster_rpw.ensure_jvm()` locates `JAVA_HOME` or standard system JDK installations (`jvm.dll` / `libjvm.so` / `libjli.dylib`), starts the JVM with configurable heap memory (`--heap` or `JVM_HEAP`), and registers the bundled JAR.
- **Arbitrary-Precision Arithmetic (`long` $\to$ `BigInteger` Fallback):**
  - Uses fast primitive 64-bit `long` cost-scaling (`GTTransport`) whenever integer bounds are safe ($p \le 8$).
  - Automatically switches to arbitrary-precision `BigInteger` flow/cost scaling (`GTTransportBigInt`) when $p \ge 9$ or dynamic ranges exceed $2^{53}$, eliminating silent integer overflow and budget-clamping distortion all the way to $p = 32$ and $>10^{41}$ cost dynamic range.
- **Lossless Infeasible-Edge Pruning (`RPW_Pruned`):**
  - Omits bipartite edges exceeding the global horizon $n \cdot ((1 + \delta/4)/k)^p$ and per-guess threshold $n \cdot (g/k)^p$ prior to graph construction—pruning up to 80–95% of edges in low intrinsic dimension without altering transport paths or $\hat{w}$.
  - Also serves as a pure-`long` reference anchor in $p$-scaling and $d$-scaling experiments to detect silent arithmetic failures in baseline solvers.
- **Modular Benchmark & Scaling Suites (`experiments/`):**
  - **ICML Reproduction & Extended Suites (`benchmark_icml_repro.py`):** Evaluates `RPW_ICML`, `RPW_LMR`, `ApproxFixedAlphaPW`, and the unmodified ICML 2025 baseline across exact-oracle, half-space, uniform, adversarial, and 2D MNIST point clouds (`SuiteE_MNIST`).
  - **Exponent Scaling Limit (`exp_p_scaling_limit.py`):** 5 modular suites (`SuiteP1_*`, `SuiteP2_*`, `SuiteP3_FixedVsPruned`) benchmarking `RPW_Pruned`, `RPW_ICML` (`RPW-fixed`), `RPW_LMR`, and `RPW_ICML_PubRepo` across $p = 1 \dots 32$ with inline silent-failure invariant checks.
  - **Dimension Scaling (`exp_dimension_scaling.py`):** 3 modular suites (`SuiteD1_AmbientConcentration`, `SuiteD2_IntrinsicVsAmbient`, `SuiteD3_NoiseRobustness`) quantifying empirical measure convergence ($W_p(\mu_n, \nu_n) = \Theta(n^{-1/d})$), distance concentration, manifold vs. isotropic runtime, and sparse-outlier vs. dense-static noise filtering up to $d = 256$.
- **Automated Figure & Table Generation (`plot_p_scaling_limit.py`, `plot_dimension_scaling.py`, `plot_benchmark_repro.py`):** Parses standardized experiment CSVs to produce publication-ready `.png`/`.pdf` figures in `results/figures/` alongside Markdown and LaTeX (`booktabs`) summary tables in `results/`.
- **Verification & Falsification Test Suite (`tests/`):** Automated unit, high-$p$ LP oracle, combinatorial matching oracle, and hardware-fault falsification tests.
- **Immutable Publication Baseline Safeguard:** `ensure_pub_snapshot()` automatically provisions and verifies an isolated Git worktree (`../FasterRPW-pub`) locked to tag `v1.0-icml2025-pub` (`aa7947f`) before running baseline comparisons.

---

## Repository Structure

```text
FasterRPWExpanded/
├── pyproject.toml                         # Package metadata, dependencies, and JAR packaging
├── README.md
├── CONTRIBUTING.md                        # Architectural contracts, build rules, & contributor checklist
├── src/
│   ├── optimaltransport/                  # Java Gabow-Tarjan min-cost flow source files
│   │   ├── Mapping.java                   # Scaling controller, lossless pruning & long/BigInt dispatch
│   │   ├── GTTransport.java               # Fast 64-bit primitive long Gabow-Tarjan solver
│   │   ├── GTTransportBigInt.java         # Arbitrary-precision BigInteger Gabow-Tarjan solver
│   │   └── Graph.java                     # Bipartite residual graph representation
│   └── faster_rpw/
│       ├── __init__.py                    # Public API: RPW_ICML, RPW_Pruned, RPW_LMR, ensure_jvm()
│       ├── solver.py                      # Python wrappers, AP curve extraction & root finding
│       ├── utils.py                       # Normalized Euclidean distance & cost matrix helpers
│       └── optimaltransport.jar           # Compiled Java backend bundled in package
├── tests/
│   ├── _template_test.py                  # Copy-paste boilerplate for new test_*.py suites
│   ├── test_and_audit.py                  # Java signature audit & high-p (p=2..32) HiGHS LP oracle suite
│   ├── test_rpw_stress_and_falsification.py # >10^41 dynamic-range combinatorial oracle & falsification tests
│   └── test_experiments_smoke.py          # Cross-suite 1-trial smoke test & delta audit
├── experiments/
│   ├── _template_experiment.py            # Copy-paste boilerplate for new exp_*.py suites
│   ├── benchmark_icml_repro.py            # Multi-suite ICML reproduction runner
│   ├── benchmark_extended_suites.py       # Extended distributions & MNIST suites
│   ├── exp_p_scaling_limit.py             # Exponent (p=1..32) scaling & overflow boundary suites
│   ├── exp_dimension_scaling.py           # Ambient vs. intrinsic dimension (d=2..256) & noise suites
│   ├── plot_p_scaling_limit.py            # Wallclock plots & Markdown/LaTeX tables for p-scaling
│   ├── plot_dimension_scaling.py          # Diagnostic figures & Markdown/LaTeX tables for d-scaling
│   ├── plot_benchmark_repro.py            # Figure generator for benchmark_icml_repro outputs
│   ├── run_overnight.sh                   # Sequential overnight experiment queue with canary checks
│   └── runner.py                          # Legacy single-run helper
├── results/                               # Local CSV outputs, tables, logs/, and figures/ (git-ignored)
└── data/                                  # Cached datasets such as MNIST (git-ignored)
```

---

## Installation

### Prerequisites
- **Python:** `>= 3.9` (tested through Python 3.14)
- **Java Development Kit (JDK):** JDK 17+ or JDK 24 (`JAVA_HOME` recommended; standard system JDK paths are also auto-detected)

### Editable Install
From the repository root:

```bash
pip install -e .
```

To include Matplotlib and scikit-learn for automated plotting and `load_digits` benchmarks:

```bash
pip install -e ".[plots]" scikit-learn
```

### Verify Installation & Run Test Suite
Run the verification and stress/falsification test suites from the repository root:

```bash
python tests/test_and_audit.py
python tests/test_rpw_stress_and_falsification.py
python -u tests/test_experiments_smoke.py
```

*(Note: If you ever modify the Java sources in `src/optimaltransport/`, rebuild the bundled JAR via:)*

```bash
javac -d /tmp/ot_build src/optimaltransport/*.java && jar cf src/faster_rpw/optimaltransport.jar -C /tmp/ot_build .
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

# 1. RPW_ICML (RPW-fixed): exact complete-graph solver with automatic BigInteger fallback
w_icml, java_s_icml = faster_rpw.RPW_ICML(100, weights, weights, C, delta=0.1, k=1.0, p=2)

# 2. RPW_Pruned: lossless global + per-guess infeasible-edge pruning
w_pruned, java_s_pruned = faster_rpw.RPW_Pruned(100, weights, weights, C, delta=0.1, k=1.0, p=2)

# 3. RPW_LMR: single-shot NeurIPS 2023 baseline
w_lmr, java_s_lmr = faster_rpw.RPW_LMR(100, weights, weights, C, delta=0.1, k=1.0, p=2)

print(f"RPW_ICML  : w_hat={w_icml:.6f} (Java time: {java_s_icml:.4f}s)")
print(f"RPW_Pruned: w_hat={w_pruned:.6f} (Java time: {java_s_pruned:.4f}s)")
print(f"RPW_LMR   : w_hat={w_lmr:.6f} (Java time: {java_s_lmr:.4f}s)")
```

---

## Running Experiments & Reproducing Figures

All experiment runners accept `--list-suites`, `--suite <alias ...>`, `--heap=-Xmx12g`, and `--out <custom.csv>`.

### 1. Exponent ($p$) Scaling Suites (`exp_p_scaling_limit.py`)
```bash
# List all configured p-scaling suites and aliases
python experiments/exp_p_scaling_limit.py --list-suites

# Head-to-head RPW-fixed vs RPW-Pruned across p = 2..32
python -u experiments/exp_p_scaling_limit.py --suite pruned --heap=-Xmx12g

# 4-way comparison (RPW-Pruned, RPW-fixed, RPW-ICML-Pub, RPW-LMR) for p = 2..10
python -u experiments/exp_p_scaling_limit.py --suite comparison comparison-uniform --heap=-Xmx12g

# High-p ceiling sweep (p = 1..32, 300s timeout, 5 trials per n)
python -u experiments/exp_p_scaling_limit.py --suite highp highp-halfspace --heap=-Xmx12g

# Generate figures (results/figures/*.png, *.pdf) and Markdown/LaTeX tables (results/*_table.*)
python experiments/plot_p_scaling_limit.py
```

### 2. Dimension ($d$) Scaling Suites (`exp_dimension_scaling.py`)
```bash
# List all configured dimension-scaling suites and aliases
python experiments/exp_dimension_scaling.py --list-suites

# Suite D1: Ambient dimension concentration on Uniform([0,1]^d), d = 2..256
python -u experiments/exp_dimension_scaling.py --suite ambient --heap=-Xmx12g
python experiments/plot_dimension_scaling.py

# Suite D2: Isotropic uniform vs structured-fraction, 2D embedded manifold (d = 8..256), & load_digits (d = 64)
python -u experiments/exp_dimension_scaling.py --suite intrinsic --heap=-Xmx12g
python experiments/plot_dimension_scaling.py

# Suite D3: 2x2 noise-filtering audit (10% outliers vs dense static x uniform vs manifold, d = 2..128)
python -u experiments/exp_dimension_scaling.py --suite noise --heap=-Xmx12g
python experiments/plot_dimension_scaling.py
```

### 3. ICML 2025 Reproduction Benchmarks (`benchmark_icml_repro.py`)
```bash
python experiments/benchmark_icml_repro.py --list-suites
python -u experiments/benchmark_icml_repro.py --suite oracle halfspace uniform adversarial mnist --heap=-Xmx12g
python experiments/plot_benchmark_repro.py
```

### 4. Overnight Sequential Batch Runner (`run_overnight.sh`)
Runs fail-fast canary checks first, then executes queued suites with live timestamped logging to `results/logs/`:

```bash
JVM_HEAP=-Xmx12g bash experiments/run_overnight.sh
```

*(Tip on Windows: disable AC sleep before unattended overnight runs via `powercfg /change standby-timeout-ac 0`.)*

---

## Publication Baseline Isolation (`v1.0-icml2025-pub`)

To guarantee exact reproducibility against the original ICML 2025 implementation without risking code drift:
- Commit `aa7947f` is tagged as `v1.0-icml2025-pub`.
- Running `benchmark_icml_repro.py` or `exp_p_scaling_limit.py` automatically checks out that tag into a sibling read-only worktree (`../FasterRPW-pub`) via `ensure_pub_snapshot()` and executes the unmodified baseline solver in an isolated subprocess.

---

## Contributing & Extending

Before adding a new solver optimization, experiment suite, or verification test, read **[CONTRIBUTING.md](CONTRIBUTING.md)** for the repository contracts (`SUITES` registry, CLI flags, 19-column CSV schema, and `FasterRPW-pub` subprocess isolation):
- **New Experiment Suite:** Copy [`experiments/_template_experiment.py`](experiments/_template_experiment.py) to `experiments/exp_<topic>.py`.
- **New Test Suite:** Copy [`tests/_template_test.py`](tests/_template_test.py) to `tests/test_<feature>.py`.
