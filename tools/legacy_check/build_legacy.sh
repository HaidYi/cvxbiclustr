#!/usr/bin/env bash
# Builds the cvxclustr 0.3 reference implementation (the last pre-refactoring commit) so that
# compare_with_legacy.py can check the new package against it.
#
#   tools/legacy_check/build_legacy.sh <output-dir> [dependency-prefix]
#
# The legacy code needs a C++ compiler, OpenBLAS, OpenMP, igraph 0.8.x and argp, e.g.
#   conda install -c conda-forge "igraph=0.8.3" argp-standalone openblas llvm-openmp
# The dependency prefix defaults to $CONDA_PREFIX.
#
# Produces
#   <output-dir>/src/    the original sources and scripts; cvxclustr_path is built exactly as
#                        the original Makefile does
#   <output-dir>/exact/  the same scripts with a binary built with -ffp-contract=off that
#                        prints the solution with %.17g instead of %g; it is bit-comparable
#                        with a cvxbiclustr build configured with
#                        -DCVXBICLUSTR_LEGACY_RNG=ON -DCMAKE_CXX_FLAGS=-ffp-contract=off
set -euo pipefail

OUT=${1:?usage: build_legacy.sh <output-dir> [dependency-prefix]}
PREFIX=${2:-${CONDA_PREFIX:?pass the dependency prefix or activate the conda environment}}
REV=4672fbb  # last commit of cvxclustr 0.3 (autotools + Popen design)

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
mkdir -p "$OUT/src"
git -C "$REPO" archive "$REV" | tar -x -C "$OUT/src"
cd "$OUT/src"

mkdir -p include/cvxclustr
cp lib/cvxclustr-0.3/src/cvxclustr.h include/cvxclustr/

# Only change for the exact build: print the solution with full precision.
sed 's/fprintf(stream, "%g\\n", v\[j\]);/fprintf(stream, "%.17g\\n", v[j]);/' \
  lib/cvxclustr-0.3/src/util.cpp > lib/cvxclustr-0.3/src/util_fullprec.cpp
grep -q '%.17g' lib/cvxclustr-0.3/src/util_fullprec.cpp || { echo "failed to patch util.cpp" >&2; exit 1; }

CXX=${CXX:-c++}
if [[ "$(uname)" == "Darwin" ]]; then
  OPENMP=(-Xclang -fopenmp)
  LIBS=(-ligraph -lopenblas -lomp -largp)
else
  OPENMP=(-fopenmp)
  LIBS=(-ligraph -lopenblas)
fi
COMMON=(-O3 -std=c++11 -w "${OPENMP[@]}" -I include -I "$PREFIX/include")
LINK=(-L "$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" "${LIBS[@]}")
LIB_SOURCES=(lib/cvxclustr-0.3/src/{cvxclustr,fasta,pgd,spblas}.cpp)

"$CXX" "${COMMON[@]}" "${LIB_SOURCES[@]}" lib/cvxclustr-0.3/src/util.cpp \
  cvxclustr_path.cpp mmio.cpp "${LINK[@]}" -o cvxclustr_path
"$CXX" "${COMMON[@]}" -ffp-contract=off "${LIB_SOURCES[@]}" lib/cvxclustr-0.3/src/util_fullprec.cpp \
  cvxclustr_path.cpp mmio.cpp "${LINK[@]}" -o cvxclustr_path_exact

# The legacy driver script expects its binary next to it as `cvxclustr_path`: give the exact
# build its own copy of the scripts.
mkdir -p "$OUT/exact"
cp cvxclustr.py postprocessing.py "$OUT/exact/"
cp cvxclustr_path_exact "$OUT/exact/cvxclustr_path"

echo "legacy build ready in $OUT (src/: original build, exact/: bit-comparable build)"
