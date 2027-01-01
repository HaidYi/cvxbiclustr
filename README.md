# cvxbiclustr — fast convex biclustering with compression (COBRAC)

`cvxbiclustr` computes the full solution path of **convex biclustering** [2] with the
compression-accelerated algorithm of **COBRAC** [1], and turns it into row/column
clusterings, hierarchical trees and heatmaps.

The numerical core is written in modern C++17 (OpenBLAS + OpenMP) and exposed to Python
through [pybind11](https://pybind11.readthedocs.io), so it is used like any other NumPy /
SciPy library: arrays in, arrays out, no temporary files or subprocesses.

```python
import cvxbiclustr as cb
from cvxbiclustr import plotting

X = cb.datasets.load_dataset("president")          # pandas DataFrame, 44 presidents x 75 words
path = cb.bicluster(X, gammas=[3, 5, 10, 20, 50, 100, 150, 200, 500, 1000])

level = path[path.find(50)]
level.row_labels, level.col_labels                  # cluster labels of rows / columns
level.U                                             # biclustered (smoothed) matrix
plotting.clustermap(path, level=level)              # heatmap + row/column dendrograms
```

<p align="center">
<img src="https://raw.githubusercontent.com/HaidYi/cvxbiclustr/main/docs/images/president_clustermap.png" alt="Biclustered heatmap of the president data with row and column dendrograms" width="760" />
</p>

---

## Installation

```bash
pip install "cvxbiclustr[plot]"
```

This installs a prebuilt wheel that already contains the BLAS and OpenMP libraries, so no
compiler is needed. Wheels are available for Python 3.9 to 3.15 on Linux (x86_64 and arm64,
glibc 2.28 or newer) and macOS 14 or newer (Apple silicon and Intel). The `[plot]` extra
installs matplotlib for the plotting functions.

There is also a **Docker** image for x86_64 and arm64:

```bash
docker run --rm -v "$PWD/output:/output" ghcr.io/haidyi/cvxbiclustr      # example, writes output/president.json
docker run --rm -it ghcr.io/haidyi/cvxbiclustr python                    # interactive session
```

Check the installation:

```python
>>> import cvxbiclustr
>>> cvxbiclustr.build_info()
{'version': '0.4.0', 'blas': 'OpenBLAS', 'openmp': True, 'max_threads': 11, 'legacy_rng': False, 'compiler': '...'}
```

### Building from source

On other platforms, or to link against your own BLAS, build the package from a clone of the
repository. You need a C++17 compiler, **OpenBLAS** and an **OpenMP** runtime; CMake and
pybind11 are fetched automatically by `pip`. Pick one way to get the native dependencies,
then install the package from the repository root.

**conda (Linux and macOS)**

```bash
conda create -n cvxbiclustr -c conda-forge python=3.11 "libopenblas=*=*openmp*" openblas llvm-openmp
conda activate cvxbiclustr
pip install ".[plot]"
```

**macOS with Homebrew** (Xcode command line tools provide the compiler)

```bash
brew install openblas libomp
pip install ".[plot]"
```

**Ubuntu / Debian**

```bash
sudo apt install build-essential cmake libopenblas-openmp-dev
pip install ".[plot]"
```

**Docker**

```bash
docker build -t cvxbiclustr -f docker/Dockerfile .
docker run --rm -v "$PWD/output:/output" cvxbiclustr      # writes output/president.json
```

Without OpenBLAS the build falls back to Apple Accelerate (macOS) or any CBLAS found by
CMake (choose with `pip install . -Ccmake.define.CVXBICLUSTR_BLAS=Generic`); without OpenMP
it builds a single-threaded version.

## Documentation

* **[Tutorial](https://github.com/HaidYi/cvxbiclustr/blob/main/docs/tutorial.md)** —
  the model, the API, weights, trees, plots and the CLI, step by step on real data.
* API reference — every public function and class has a NumPy-style docstring
  (`help(cvxbiclustr.bicluster)`).

### API at a glance

| | |
|---|---|
| `bicluster(X, gammas, ...)` | solve the path, returns a `BiclusterPath` |
| `ConvexBiclustering(...).fit(X)` | scikit-learn style estimator (`row_labels_`, `column_labels_`, `path_`) |
| `BiclusterPath` | sequence of `PathLevel`s; `row_linkage()`/`col_linkage()` (SciPy trees), `to_json()` |
| `PathLevel` | `gamma`, `row_labels`, `col_labels`, `U`, `U_compressed`, diagnostics |
| `gaussian_knn_weights(X, k, phi)` | the default sparse fusion weights |
| `cvxbiclustr.plotting` | `clustermap`, `dendrogram`, `path_heatmaps`, `animate_path`, `cluster_counts` |
| `cvxbiclustr.datasets` | `president`, `lung100`, `lung500` example data |
| `cvxbiclustr` (command line) | drop-in replacement of the old `cvxclustr.py` script |

### Command line

```bash
cvxbiclustr --data data/president.csv --gamma 3,5,10,20,50,100,150,200,500,1000 \
            --col_knn 2 --row_knn 4 --tol 0.001 --output president.json
```

Same options and the same JSON output (`rowJSON`, `colJSON`, `rowName`, `colName`,
`matrix0`, `matrix<gamma>`) as `cvxclustr.py` of version 0.3, which the
[online server](https://cvxbiclustr.ericchi.com/) visualizes. Run `cvxbiclustr -h` for all options.

## Project layout

```
cpp/include/cvxbiclustr/   C++ library headers (CsrMatrix, WeightedGraph, BiclusterProblem,
                           DifferenceOperator, DualSolver/FastaSolver/PgdSolver, PathSolver)
cpp/src/                   C++ implementation
cpp/bindings/              pybind11 module (cvxbiclustr._core)
cpp/tests/                 C++ unit tests (CTest)
src/cvxbiclustr/           Python package (API, weights, path/trees, plotting, CLI, datasets)
tests/                     Python tests (pytest)
tools/legacy_check/        regression check against cvxclustr 0.3
CMakeLists.txt, cmake/     build system (CMake + scikit-build-core, replaces autotools)
```

### Development

```bash
pip install --no-build-isolation -e ".[test]"      # needs scikit-build-core and pybind11 installed
pytest                                              # Python tests
cmake -S . -B build -DCVXBICLUSTR_BUILD_TESTS=ON && cmake --build build && ctest --test-dir build
```

The C++ library can also be installed on its own and used from CMake projects:

```bash
cmake -S . -B build && cmake --build build && cmake --install build --prefix <prefix>
# downstream CMakeLists.txt:  find_package(cvxbiclustr) ... target_link_libraries(app PRIVATE cvxbiclustr::core)
```

## What changed in 0.4 (from cvxclustr 0.3)

* **One Python package** instead of a Python script calling a separately built binary
  through `Popen` and text files. The C++ code runs in-process (GIL released, Ctrl-C works).
* **CMake** (with scikit-build-core for the Python build) replaces autotools and the Makefile.
* **Modern C++17**: classes with RAII ownership (no `malloc`/`free`), exceptions instead of
  `abort()`, a solver interface (`DualSolver`) with FASTA and PGD implementations, 64-bit
  indices, and `const`-correct interfaces.
* **igraph is no longer needed**: connected components use a union-find with the same
  component numbering.
* **Same results.** With the regression-test build the new code reproduces 0.3 **bit for
  bit** on all example data sets (weights, every solution, clusterings, iteration counts
  and the JSON output); see [tools/legacy_check](https://github.com/HaidYi/cvxbiclustr/blob/main/tools/legacy_check/README.md).
* **Reproducibility**: FASTA's random step-size probe now uses a seeded `std::mt19937`
  (identical on every platform) instead of the C library `rand()`, and results no longer
  depend on the number of threads.
* **Fix**: the PGD solver ignored the multiplicities of the compressed problem after the
  first gamma; it now solves the weighted problem like FASTA.
* New: visualization (heatmaps with dendrograms, path small multiples, animations), SciPy
  linkage matrices, scikit-learn style estimator, tests.

## References

[1] Haidong Yi, Le Huang, Gal Mishne, Eric C. Chi, "COBRAC: a fast implementation of convex
biclustering with compression", *Bioinformatics* 37(20), 3667–3669, 2021.
https://doi.org/10.1093/bioinformatics/btab248

[2] Eric C. Chi, Genevera I. Allen, Richard G. Baraniuk, "Convex biclustering",
*Biometrics* 73(1), 10–19, 2017.

[3] Tom Goldstein, Christoph Studer, Richard Baraniuk, "A field guide to forward-backward
splitting with a FASTA implementation", arXiv:1411.3406, 2014.
