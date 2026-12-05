# Faster $(p, k)$-Robust Partial Wasserstein (`FasterRPWExpanded`)

Reproducible experimental benchmark suite and 64-bit patched implementation for computing the $(p, k)$**-Robust Partial Wasserstein (**$(p, k)$**-RPW)** distance via capacity-scaled Gabow–Tarjan min-cost flow.

This repository provides:

1. **Patched 64-bit Solver (`RPW_ICML_Fixed`)**: Resolves 32-bit integer overflow bottlenecks in the original ICML 2025 reference implementation while preserving exact theoretical parameters ($s_1 = \frac{2pn}{\delta}$, $s_2 = \frac{g^p \delta}{2p}$, $\text{max\_iters} = \lceil 8p/\delta^2 \rceil$).

2. **Modular Reproducibility Suite (`benchmark_icml_repro.py`)**: Compares `RPW_ICML_Fixed`, the untouched ICML 2025 publication snapshot (`RPW_ICML_PubRepo`), Raghvendra et al. (2024) (`RPW_LMR`), fixed-$\alpha$ partial Wasserstein (`Approx_FixedAlpha_PW`), and an exact HiGHS linear programming oracle (`Exact_RPW_LP`).

3. **Exponential** $p$**-Scaling Breakdown Benchmark (`exp_p_scaling_limit.py`)**: Isolates the theoretical linear-in-$p$ vs. exponential-in-$p$ ($\mathcal{O}((2/\delta)^p)$) runtime and memory breakdown boundaries.

4. **Automated Visualization & Table Generator (`plot_benchmark_repro.py`)**: Produces 300 DPI PNG/PDF figures and publication-ready Markdown/LaTeX (`booktabs`) tables directly from CSV logs.

## 1. Repository Structure

```
FasterRPWExpanded/
├── optimaltransport.jar        # Patched 64-bit Java Gabow-Tarjan min-cost flow engine
├── RPW.py                      # Core Python wrapper & continuous intersection root-finder
├── benchmark_icml_repro.py     # Main modular benchmark suite (Oracle, HalfSpace, Uniform, Adversarial)
├── exp_p_scaling_limit.py      # Hard breakdown threshold sweep across Wasserstein orders p = 2..10
├── plot_benchmark_repro.py     # Automated figure (PNG/PDF) and LaTeX/Markdown table generator
├── results/                    # Auto-created directory for timestamped CSV logs
│   └── figures/                # Auto-created directory for generated plots and tables
└── README.md                   # This documentation

```

## 2. Reproducing the Original ICML 2025 Publication Snapshot (`v1.0-icml2025-pub`)

To guarantee permanent, tamper-proof reproducibility even after development branches are merged into `main`, the exact May 29, 2025 publication state is preserved under the immutable annotated Git tag **`v1.0-icml2025-pub`**.

To check out the untouched publication snapshot into the sibling `../FasterRPW-pub` directory expected by `benchmark_icml_repro.py` (without re-cloning the repository), run:

```bash
git fetch --tags
git worktree add ../FasterRPW-pub v1.0-icml2025-pub
```

* **Verifying the exact diff** between the original ICML 2025 snapshot and the current patched codebase:
  ```bash
  git diff v1.0-icml2025-pub..HEAD
  ```
* **If `../FasterRPW-pub` is omitted**, `benchmark_icml_repro.py` automatically logs `RPW_ICML_PubRepo` as `MISSING_DIR` and executes all remaining solvers without interruption.

## 3. Environment Setup

### Prerequisites

* **Python 3.10+** (64-bit)

* **Java JDK 17 or 21** (64-bit, required so `-Xmx12g` heap allocation works and `jvm.dll` / `libjvm.so` matches 64-bit Python)

### Step 1: Install Python Dependencies

```bash
python -m pip install numpy scipy jpype1 pandas matplotlib
```

### Step 2: Verify Java & `JAVA_HOME`

Ensure `java -version` reports a **64-Bit Server VM**. If JPype raises `JVMNotFoundException`, export `JAVA_HOME` to your JDK root:

* **Windows (Git Bash):**

  ```bash
  export JAVA_HOME="/c/Program Files/Microsoft/jdk-21.0.5.11-hotspot"
  ```

* **Linux / macOS:**

  ```bash
  export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
  ```

## 4. Running Experiments

All scripts automatically create `results/` and flush every trial row immediately to disk so partial progress is never lost on long sweeps.

### A. Main Modular Benchmark (`benchmark_icml_repro.py`)

Run **all suites** (Oracle + HalfSpace + Uniform + Adversarial):

```bash
python -u benchmark_icml_repro.py
```

Run **individual suites** (or any combination) using `--suite` (`-s`):

```bash
# 1. Exactness & additive delta-slack audit vs. HiGHS LP oracle (n = 80, p in {2,3,4})
python -u benchmark_icml_repro.py --suite oracle

# 2. HalfSpace_2D scaling sweep across n, p, and delta
python -u benchmark_icml_repro.py --suite half_space

# 3. Uniform_2D unit-square scaling sweep across n, p, and delta
python -u benchmark_icml_repro.py --suite uniform

# 4. Adversarial worst-case stress tests (large w*, tiny w*, lattice ties, steep k)
python -u benchmark_icml_repro.py --suite adversarial

# 5. Run multiple specific suites together
python -u benchmark_icml_repro.py --suite uniform adversarial
```

#### Available CLI Options for `benchmark_icml_repro.py`

| Flag | Default | Description | 
| ----- | ----- | ----- | 
| `--suite`, `-s` | *(all suites)* | One or more suites: `oracle` (`SuiteA_ExactOracle`), `half_space` (`SuiteB1_HalfSpace`), `uniform` (`SuiteB2_Uniform`), `adversarial` (`SuiteD_Adversarial`). | 
| `--heap` | `-Xmx12g` | JVM maximum heap size passed to JPype (also reads `$JVM_HEAP`). | 
| `--pub-dir` | `../FasterRPW-pub` | Directory of the untouched ICML 2025 snapshot repo (also reads `$PUB_DIR`). | 
| `--pub-timeout` | `60.0` | Per-trial wall-clock timeout (seconds) for `RPW_ICML_PubRepo` subprocesses. | 
| `--out` | `results/benchmark_icml_repro_<suite>_<ts>.csv` | Custom output CSV path. | 
| `--list-suites` | — | Print all available suites, config counts, and aliases, then exit. | 

### B. Exponential $p$-Scaling Breakdown Sweep (`exp_p_scaling_limit.py`)

Tests $p \in \{2, \dots, 10\}$ at $\delta = 0.10$ across $n \in \{500, 1000, 2000\}$ in isolated subprocesses with a strict per-trial timeout (`300s` default):

```bash
JVM_HEAP=-Xmx12g TIMEOUT_SEC=300 python -u exp_p_scaling_limit.py
```

* Once a solver fails all trials at order $p$ (e.g., `TIMEOUT(>300s)` or `OOM`), subsequent $p' > p$ for that $n$ are explicitly logged as `SKIP_MONOTONE(p=<k>:<reason>)` in the CSV for full transparency without wasting compute.

### C. Generating Publication Plots & Tables (`plot_benchmark_repro.py`)

Generate 300 DPI PNG/PDF plots and Markdown/LaTeX tables from the latest CSV (or pass a specific CSV path):

```bash
python plot_benchmark_repro.py
# Or specify an exact CSV file:
python plot_benchmark_repro.py results/benchmark_icml_repro_all_2026-12-04-17-27.csv
```

Outputs are written to `results/figures/`:

* `fig1_appendixC_p_scaling.{png,pdf}` — Runtime & peak JVM heap vs. $p$ with annotated `OOM` thresholds.

* `fig2_appendixC_delta_scaling.{png,pdf}` — Runtime & Gabow–Tarjan phase count vs. $\delta$.

* `fig3_oracle_accuracy.{png,pdf}` — Approximation error $\vert{}\hat{w} - w^*\vert{}$ against the HiGHS LP oracle.

* `tables_benchmark_repro.md` & `tables_benchmark_repro.tex` — Formatted summary tables (`mean ± std`).

## 5. How to Modify and Extend Experiments

`benchmark_icml_repro.py` is structured so you can add new distributions, parameter sweeps, or entire experiment suites without touching solver internals.

### 1. Adding Parameter Configurations to an Existing Suite

In `benchmark_icml_repro.py`, locate `get_suite_configs()` (Section 5). Each experiment row is an 11-element tuple:

```python
# (dataset, n, d, p, delta, k, trials, do_exact, do_pub, do_lmr, do_fa)
("uniform", 3000, 2, 4, 0.10, 1.0, 2, False, False, True, True),
```

* **`dataset`**: Name registered in `generate_dataset()` (e.g., `"half_space"`, `"uniform"`, `"normal"`, `"adv_far_clusters"`).

* **`n`, `d`, `p`, `delta`, `k`**: Sample size, ambient dimension, Wasserstein order, additive slack $\delta$, and RPW slope $k$.

* **`trials`**: Number of independent random seeds (`seed = 1000 * trial + n + 17 * p + int(100 * delta)`).

* **`do_exact`**: Run `Exact_RPW_LP` (keep `False` for $n > 200$, as LP size is $n^2$).

* **`do_pub`, `do_lmr`, `do_fa`**: Toggle `RPW_ICML_PubRepo`, `RPW_LMR`, and `Approx_FixedAlpha_PW` (`RPW_ICML_Fixed` always runs).

### 2. Adding a New Synthetic or Adversarial Dataset

1. Open `generate_dataset(n, d, mode=..., rng=...)` in Section 3 of `benchmark_icml_repro.py`.

2. Add a new `elif mode == "my_new_dataset":` branch returning `(A, B)` as `np.ndarray` shapes `(n, d)` supported on $[0, 1]^d$ (so cost matrix entries satisfy $C_{ij} \in [0, 1]$).

3. Reference `"my_new_dataset"` in any tuple inside `get_suite_configs()`.

### 3. Adding a Brand-New Modular Suite

1. Add a new key (e.g., `"SuiteE_HighDim": [ ... ]`) to the dictionary returned by `get_suite_configs()`.

2. Add `"SuiteE_HighDim"` to `ALL_SUITES` and add any convenient CLI shorthand to `SUITE_ALIASES` (Section 1):

   ```python
   SUITE_ALIASES["highdim"] = "SuiteE_HighDim"
   ```

3. Run immediately via `python -u benchmark_icml_repro.py --suite highdim`.

## 6. Numerical Limits & Telemetry Notes

* **Signed 64-bit `long` Scaling Guard (`INT64_SCALE_LIM`)**: In `Mapping.java`, edge costs are discretized as `(long)(C[i][j] / s2)`. Because $s_2 = \frac{(\delta/4)^p \delta}{2p}$, values of $p > 10$ at $\delta = 0.10$ push $1/s_2$ past `Long.MAX_VALUE` ($\approx 9.22 \times 10^{18}$). Both `benchmark_icml_repro.py` and `exp_p_scaling_limit.py` check `(max_c / s2) <= 9.0e18` prior to execution and record `INT64_SCALE_LIM` rather than allowing silent overflow.

* **Memory Metrics (`jvm_mb` vs. `rss_mb`)**:

  * `jvm_mb` measures peak Java heap delta around each solver invocation (`Runtime.totalMemory() - Runtime.freeMemory()`).

  * `rss_mb` measures peak OS process resident set size (via `resource.getrusage` on Linux/macOS and `ctypes` `GetProcessMemoryInfo` on Windows).

* **Viewing Output Files Locally**:

  * **Windows:** `explorer.exe results\figures`

  * **macOS:** `open results/figures`

  * **Linux:** `xdg-open results/figures`