# Contributing to FasterRPWExpanded

This guide defines the architectural contracts, naming standards, and build/test workflows for `FasterRPWExpanded`. Following these rules ensures that any human researcher or AI coding agent can add a new solver feature, experiment suite, or verification test by reading only `README.md`, this file, and the corresponding `_template_*.py` file.

---

## 1. Repository Layout

* `src/optimaltransport/` — Core Java implementation (`Mapping.java`, `GTTransport.java`, `GTTransportBigInt.java`). Compiled into `src/faster_rpw/optimaltransport.jar`.
* `src/faster_rpw/` — Python package (`__init__.py`, `solver.py`, `utils.py`) wrapping the JVM via JPype (`faster_rpw.ensure_jvm(heap)`).
* `experiments/` — Reproducible benchmark scripts (`benchmark_*.py`, `exp_*.py`), plotting scripts (`plot_*.py`), and the canonical boilerplate `experiments/_template_experiment.py`.
* `tests/` — Verification, stress, and smoke test suites (`test_*.py`) plus the canonical boilerplate `tests/_template_test.py`.
* `data/` — Cached benchmark datasets (e.g., MNIST).
* `results/` — Generated CSV outputs (git-ignored; never commit raw benchmark CSVs).

---

## 2. Standardized File Documentation Header (All Code, Test, Experiment & Plot Files)

Every `.py` and `.java` file in `src/`, `experiments/`, and `tests/` **must** begin with a structured text-only documentation header (`"""..."""` in Python, `/* ... */` in Java) so humans and AI agents can immediately assess downstream impact before making edits. The header must include:

1. **`FILE:`** — Repository-relative path.
2. **`PURPOSE:`** — Concise prose description of the module and its architectural role.
3. **`INTERNAL DEPENDENCIES:`** — All internal repo files imported, wrapped, or read by this file.
4. **`REFERENCED BY:`** — All internal repo files (including `.sh`/`.sbatch` runners, plotting scripts, and tests) that import, call, or depend on this file.
5. **`ENTRY POINT / MAIN API:`** — Signature and parameter documentation for `main()` or primary exported classes/functions.

When adding a new file or adding an import between existing files, update the `INTERNAL DEPENDENCIES` and `REFERENCED BY` lists in both affected files.

---

## 3. Java Build & Rebuild Workflow

Whenever you modify any file in `src/optimaltransport/*.java`, recompile and repackage `src/faster_rpw/optimaltransport.jar` before running Python tests or benchmarks:

```bash
mkdir -p build/classes
javac --release 8 -d build/classes src/optimaltransport/*.java
jar cf src/faster_rpw/optimaltransport.jar -C build/classes .
```

Verify that JPype resolves the newly built JAR rather than a stale copy or worktree:

```bash
python -c "import faster_rpw, jpype; faster_rpw.ensure_jvm('-Xmx2g'); print(jpype.JClass('optimaltransport.Mapping').class_.getProtectionDomain().getCodeSource().getLocation().getPath())"
```

---

## 4. Experiment Script Contract (`experiments/exp_*.py`)

To create a new experiment, copy `experiments/_template_experiment.py` to `experiments/exp_<topic>.py`. Every experiment file **must** adhere to four contracts:

1. **Module-Level `SUITES` Registry:**
   Expose a top-level dictionary `SUITES` mapping canonical suite names (`"Suite<Topic>_<Name>"`) to suite configuration dictionaries containing `aliases`, `description`, `dataset`, `n_values`, `p_values`, `d_values`, `delta`, `trials`, and `solvers`.
2. **Standardized CLI Flags:**
   Support `--suite` (accepting canonical names, lowercase aliases, or `all`), `--list-suites`, `--heap` (default `$JVM_HEAP` or `-Xmx12g`), and `--out` (defaulting to `results/<script>_<suite>_<YYYY-MM-DD-HH-MM>.csv`).
3. **Uniform CSV Output Schema & Row-by-Row Flushing:**
   Write the standard 19-column header (`suite, dataset, n, d, p, delta, trial, method, status, w_hat, wall_s, java_s, guesses, bigint_guesses, pruned_pct, gt_iters, ap_len, jvm_mb, rss_mb`) and call `f.flush()` after every row so partial progress survives timeouts.
4. **JVM & Legacy Snapshot Isolation:**
   * Initialize the JVM once via `faster_rpw.ensure_jvm(args.heap)`.
   * Never import `../FasterRPW-pub` in-process. Any comparison against `RPW_ICML_PubRepo` (`v1.0-icml2025-pub` / `aa7947f`) must run inside a `subprocess.run` worker that injects `sys.modules["optimaltransport"] = jpype.JPackage("optimaltransport")` after `startJVM` (required under JDK 24+) and asserts `ProtectionDomain` JAR provenance.

---

## 5. Test Suite Contract (`tests/test_*.py`)

To create a new test file, copy `tests/_template_test.py` to `tests/test_<feature>.py`. Every test file **must** satisfy:

1. **Dual Execution Support:** Run cleanly both under `pytest` (`pytest -s tests/test_<feature>.py`) and directly as a script (`python -u tests/test_<feature>.py`).
2. **Oracle & $\delta$-Tolerance Verification:** Any solver optimization or pruning change must be verified against `Exact_RPW_LP` (or `RPW_ICML_Fixed`) to confirm $|\hat{w} - w^*| \le \delta + \frac{1}{n} + 10^{-6}$.
3. **Clean Temporary Artifacts:** Use `tempfile.TemporaryDirectory()` for any intermediate CSV/npy artifacts so `results/` stays clean.
4. **Full Smoke Check Before Merging:** Run `python -u tests/test_experiments_smoke.py` before committing changes to solvers or experiments.

---

## 6. Pre-Commit Checklist

- [ ] Standardized file documentation header present and `INTERNAL DEPENDENCIES` / `REFERENCED BY` updated.
- [ ] Java changes recompiled into `src/faster_rpw/optimaltransport.jar` (if applicable).
- [ ] New experiment exposes `SUITES` and supports `--list-suites` and `--suite all`.
- [ ] `python -u tests/test_experiments_smoke.py` passes with zero unexpected errors.
- [ ] `git status` shows no untracked temporary CSVs or `.class` artifacts outside `build/`.
---

## 7. Post-Creation Documentation & Listener Checklist

Whenever you create a new experiment (`experiments/exp_*.py`), runner (`experiments/jobs/*`), or test (`tests/test_*.py`), complete every item below before committing:

1. **Bidirectional File Headers:**
   - List all imported internal repo files in the new file's `INTERNAL DEPENDENCIES` header.
   - Add the new file's path to `REFERENCED BY` in every upstream internal module it imports.
2. **Paired Local & Cluster Runners:**
   - Create `experiments/jobs/local_<num>_<topic>.sh` from `experiments/jobs/_template_local.sh` (with `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1`).
   - Create `experiments/jobs/arc_<num>_<topic>.sbatch` from `experiments/jobs/_template_arc.sbatch` (omitting `--mem` and routing `results/` to `/mnt/beegfs/$USER`).
   - Register the `.sbatch` script in `experiments/jobs/submit_all_arc.sh` (and `.sh` in `experiments/run_overnight.sh` if applicable).
3. **Automated Smoke & Regression Listeners:**
   - Register a fast smoke/quick run of the new experiment in `tests/test_experiments_smoke.py` (and update its `INTERNAL DEPENDENCIES` header).
   - Run `python -u tests/test_experiments_smoke.py` and verify zero unexpected status codes.
4. **Dependency Manifests:**
   - Add any new third-party dependencies (e.g., `POT>=0.9.0`) to `pyproject.toml` (and `requirements.txt` if present).
5. **Project Website Portal (`web/portalContent.json`):**
   - Add or update the corresponding entry in `web/portalContent.json` (`ALGORITHMS`, `EXPERIMENTS`, `VISUALIZATIONS`, or `ENGINEERING_NOTES`) including full experimental design and fairness controls.
