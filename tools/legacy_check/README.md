# Regression check against cvxclustr 0.3

These scripts check that the refactored package computes exactly what the original
implementation (autotools library + `cvxclustr_path` binary + `cvxclustr.py`, git commit
`4672fbb`) computed.

## How to run

```bash
# 1. dependencies of the legacy code (igraph 0.8 and argp are needed only for this check)
conda install -c conda-forge "igraph=0.8.3" argp-standalone openblas llvm-openmp scikit-learn

# 2. build the legacy reference from git history
tools/legacy_check/build_legacy.sh /tmp/legacy

# 3a. bit-exact comparison: build cvxbiclustr in its compatibility configuration
pip wheel . --no-deps -w /tmp/wheels \
    -Ccmake.define.CVXBICLUSTR_LEGACY_RNG=ON "-Ccmake.define.CMAKE_CXX_FLAGS=-ffp-contract=off"
pip install --no-deps --target /tmp/site-exact /tmp/wheels/cvxbiclustr-*.whl
PYTHONPATH=/tmp/site-exact python tools/legacy_check/compare_with_legacy.py --legacy /tmp/legacy

# 3b. default build against the original build
python tools/legacy_check/compare_with_legacy.py --legacy /tmp/legacy
```

`CVXBICLUSTR_LEGACY_RNG` makes FASTA draw its random step-size probe with the C library
`rand()` exactly as 0.3 did. `-ffp-contract=off` (also used for the reference binary)
prevents the compiler from fusing multiply-adds differently in the two code bases. The
reference binary additionally prints its solution with `%.17g` instead of `%g`. Nothing
else is changed.

Each case runs three checks:

* **weights**: `gaussian_knn_weights` vs. the legacy `kernel_weight` + `knn_weight`;
* **solver**: the legacy binary and the new C++ core on identical inputs (data and weight
  files written by the legacy preprocessing), level by level: `U`, row/column memberships
  and iteration counts;
* **pipeline**: `cvxclustr.py` vs. the new `cvxbiclustr` command on the same CSV file:
  the complete JSON output (trees and heatmaps).

The cases use the parameters of the old README and benchmark scripts on all 7 data sets in
`data/`, plus a 4-thread run and a PGD run.

## Results (macOS arm64, OpenBLAS 0.3.34, November 2026)

**Compatibility build (3a): 0 failures — bitwise identical.** For all 7 data sets
(president, lung100, lung500, tcga_breast, checker, checker_noisy, potential2):

* the kNN weights are bitwise identical;
* at every gamma (39 levels in total), `U` is bitwise identical (max |difference| = 0) and
  the memberships and the FASTA iteration counts are identical;
* the 4-thread run of the new code is identical to the single-threaded reference;
* PGD (single gamma) is bitwise identical;
* the JSON outputs of `cvxclustr.py` and `cvxbiclustr` are identical (trees equal,
  maximum heatmap difference 0.0).

**Default build (3b): 0 failures, results agree up to the solver tolerance.** The default
build differs from 0.3 in exactly two ways: the probe uses `std::mt19937` instead of `rand()`,
and the compiler may fuse multiply-adds. Both only change the iterates within the
convergence tolerance (`tol = 1e-3` by default):

* checker, checker_noisy, potential2, lung100: identical clusterings at every gamma;
* president, lung500, tcga_breast: identical at most gammas, otherwise within 1–4 clusters
  (adjusted Rand index ≥ 0.94 at every level, mostly 1.0); the largest difference in `U` is
  4 % of the largest absolute data value.

These differences are of the same size as running **either** implementation with another
random seed (e.g. on the president data, 6 seeds of the new code give 5 different
row-cluster counts at gammas 10–50 with `tol = 1e-3`). The same sensitivity exists in 0.3:
building the *original* code with and without `-ffp-contract=off` already changes its
president trees. The cause is the fusion test of the algorithm, which is unchanged from
COBRAC: an edge is declared fused when `‖λ_l + τ A_l u‖ ≤ γ w_l`, which depends on the
solver's final step size `τ`. When the Barzilai-Borwein step `τ` collapses (to ~1e-15 in
some runs with very small `tol`), almost every edge passes the test.

**Timing** (wall clock, solver only, tcga_breast, 6 gammas): 0.3 binary 11.4 s (1 thread),
7.4 s (4 threads); cvxbiclustr 9.9 s (1 thread), 6.7 s (4 threads). End-to-end, the CLI is
1.2–5× faster than `cvxclustr.py` (no subprocess, no text files).
