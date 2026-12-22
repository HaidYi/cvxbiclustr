"""Command line interface (``cvxbiclustr`` / ``python -m cvxbiclustr``).

Drop-in replacement of the ``cvxclustr.py`` script of cvxclustr 0.3: same options and the
same JSON output, but the solver runs in-process instead of through a separate binary.

Example::

    cvxbiclustr --data data/president.csv --gamma 3,5,10,20,50,100,150,200,500,1000 \\
                --col_knn 2 --row_knn 4 --tol 0.001 --output president.json
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from typing import List, Optional

from ._io import read_matrix_csv
from .api import bicluster


def _parse_gammas(text: str) -> List[float]:
    try:
        values = [float(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid gamma list {text!r} (expected e.g. 1,10,100)") from None
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError(f"invalid gamma list {text!r}: values must be non-negative")
    return values


def _read_weights(path: str):
    """Reads a Matrix Market weight matrix (as a sparse array where SciPy supports it)."""
    from scipy.io import mmread

    try:
        return mmread(path, spmatrix=False)
    except TypeError:  # SciPy < 1.12 has no `spmatrix` argument
        return mmread(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cvxbiclustr",
        description="Convex biclustering with problem compression (COBRAC).",
    )
    io = parser.add_argument_group("input / output")
    io.add_argument("--data", required=True, help="matrix file (.csv with a header row and a row-name column)")
    io.add_argument("--output", required=True, help="path of the result file (.json)")
    io.add_argument("--rgfile", default="", help="row weight matrix (Matrix Market .mtx); default: kNN weights")
    io.add_argument("--cgfile", default="", help="column weight matrix (Matrix Market .mtx); default: kNN weights")
    io.add_argument("--intermediate", default=None, help=argparse.SUPPRESS)  # accepted for compatibility

    model = parser.add_argument_group("model")
    model.add_argument("--gamma", required=True, type=_parse_gammas, help="penalty parameters, comma separated")
    model.add_argument("--row_knn", type=int, default=4, help="nearest neighbours of the row weights (default 4)")
    model.add_argument("--col_knn", type=int, default=2, help="nearest neighbours of the column weights (default 2)")
    model.add_argument("--phi", type=float, default=0.01, help="scale of the Gaussian kernel weights (default 0.01)")

    optim = parser.add_argument_group("optimization")
    optim.add_argument("--solver", choices=["fasta", "pgd"], default="fasta", help="dual solver (default fasta)")
    optim.add_argument("--max_iter", type=int, default=1000, help="maximum iterations per gamma (default 1000)")
    optim.add_argument("--tol", type=float, default=1e-3, help="convergence tolerance (default 1e-3)")
    optim.add_argument("--lr", type=float, default=1e-3, help="step size of the pgd solver (default 1e-3)")
    optim.add_argument("--seed", type=int, default=111, help="seed of FASTA's step-size probe (default 111)")
    optim.add_argument("--nthreads", type=int, default=1, help="number of OpenMP threads (default 1)")
    optim.add_argument("--verbose", type=int, choices=[0, 1], default=1, help="print progress (default 1)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.intermediate is not None:
        warnings.warn("--intermediate is no longer used and will be ignored", DeprecationWarning, stacklevel=1)

    data, row_names, col_names = read_matrix_csv(args.data)

    row_weights, col_weights = "knn", "knn"
    if args.rgfile or args.cgfile:
        # As in cvxclustr 0.3: explicit graphs replace the kNN weights, and a missing
        # graph disables fusion along that dimension.
        row_weights = _read_weights(args.rgfile) if args.rgfile else None
        col_weights = _read_weights(args.cgfile) if args.cgfile else None

    start = time.perf_counter()
    path = bicluster(
        data,
        args.gamma,
        row_weights=row_weights,
        col_weights=col_weights,
        row_knn=args.row_knn,
        col_knn=args.col_knn,
        phi=args.phi,
        solver=args.solver,
        max_iter=args.max_iter,
        tol=args.tol,
        step_size=args.lr,
        seed=args.seed,
        n_threads=args.nthreads,
        verbose=bool(args.verbose),
        row_names=row_names,
        col_names=col_names,
    )
    elapsed = time.perf_counter() - start

    path.to_json(args.output)
    if args.verbose:
        print(f"[cvxbiclustr] run_time: {elapsed:.4f} s; result written to {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
