"""User-facing API: :func:`bicluster` and the :class:`ConvexBiclustering` estimator."""

from __future__ import annotations

import inspect
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from . import _core
from .path import BiclusterPath
from .weights import gaussian_knn_weights, weights_to_edges

__all__ = ["bicluster", "ConvexBiclustering"]

WeightSpec = Union[str, None, np.ndarray, sp.spmatrix, Any]


def bicluster(
    X,
    gammas: Union[float, Sequence[float]],
    *,
    row_weights: WeightSpec = "knn",
    col_weights: WeightSpec = "knn",
    row_knn: int = 4,
    col_knn: int = 2,
    phi: float = 0.01,
    solver: str = "fasta",
    max_iter: int = 1000,
    tol: float = 1e-3,
    step_size: float = 1e-3,
    seed: int = 111,
    solver_options: Optional[Mapping[str, Any]] = None,
    n_threads: Optional[int] = 1,
    verbose: bool = False,
    row_names: Optional[Sequence[Any]] = None,
    col_names: Optional[Sequence[Any]] = None,
) -> BiclusterPath:
    r"""Convex biclustering solution path with problem compression (COBRAC).

    For every ``gamma`` (processed in increasing order) this solves

    .. math::

        \min_U \; \tfrac12 \|X - U\|_F^2
        + \gamma \Big( \sum_{(i,j)} W^{r}_{ij} \|U_{i\cdot} - U_{j\cdot}\|_2
                     + \sum_{(k,l)} W^{c}_{kl} \|U_{\cdot k} - U_{\cdot l}\|_2 \Big)

    where the sums run over the stored entries of the row and column weight matrices.
    Rows (columns) of ``U`` that become identical form a cluster; checkerboard blocks of
    ``U`` are the biclusters. After each ``gamma`` the fused rows and columns are merged,
    so the following (larger) ``gamma`` is solved on a much smaller problem.

    Parameters
    ----------
    X : array_like or pandas.DataFrame of shape (n_rows, n_cols)
        Data matrix (dense, finite). Row and column names of a DataFrame are kept.
    gammas : float or sequence of float
        Non-negative penalty parameters. They are sorted in increasing order.
    row_weights, col_weights : "knn", None, array_like or sparse matrix
        Fusion weights between rows (shape ``(n_rows, n_rows)``) and between columns
        (shape ``(n_cols, n_cols)``). ``"knn"`` (default) uses
        :func:`~cvxbiclustr.gaussian_knn_weights` with ``row_knn``/``col_knn`` and
        ``phi``; ``None`` disables fusion along that dimension (plain convex clustering
        of the other one). Every stored off-diagonal entry ``W[i, j] > 0`` is a penalty
        term, so a symmetric matrix counts each pair twice (cvxclustr 0.3 convention).
    row_knn, col_knn : int, default 4 and 2
        Neighbours used by the ``"knn"`` weights.
    phi : float, default 0.01
        Scale of the Gaussian kernel of the ``"knn"`` weights.
    solver : {"fasta", "pgd"}, default "fasta"
        Dual solver: FASTA (accelerated proximal gradient with adaptive step sizes and
        line search) or projected gradient with a fixed step size.
    max_iter : int, default 1000
        Maximum number of iterations per ``gamma``.
    tol : float, default 1e-3
        Convergence tolerance.
    step_size : float, default 1e-3
        Step size of the ``"pgd"`` solver.
    seed : int, default 111
        Seed of the random probes FASTA uses to pick its initial step size.
    solver_options : mapping, optional
        Additional solver options, see :class:`cvxbiclustr.FastaOptions` and
        :class:`cvxbiclustr.PgdOptions`.
    n_threads : int or None, default 1
        OpenMP threads; ``None`` or ``-1`` uses all available cores. Results do not
        depend on the number of threads.
    verbose : bool, default False
        Print one progress line per ``gamma``.
    row_names, col_names : sequence, optional
        Labels of the rows and columns (default: the index and columns of a DataFrame).

    Returns
    -------
    BiclusterPath
        One :class:`~cvxbiclustr.PathLevel` per ``gamma``.

    Examples
    --------
    >>> import numpy as np, cvxbiclustr as cb
    >>> X = np.random.default_rng(0).normal(size=(30, 20))
    >>> path = cb.bicluster(X, gammas=[1, 10, 100])
    >>> path[-1].row_labels.shape
    (30,)
    """
    data, frame_rows, frame_cols = _as_data_matrix(X)
    row_names = frame_rows if row_names is None else list(row_names)
    col_names = frame_cols if col_names is None else list(col_names)
    gamma_array = _as_gammas(gammas)
    n_rows, n_cols = data.shape

    W_rows = _resolve_weights(row_weights, data, row_knn, phi, "row_weights")
    W_cols = _resolve_weights(col_weights, data.T, col_knn, phi, "col_weights")
    if W_rows is None and W_cols is None:
        raise ValueError("at least one of row_weights and col_weights must be given")
    row_edges, row_w = weights_to_edges(W_rows, n_rows, "row_weights")
    col_edges, col_w = weights_to_edges(W_cols, n_cols, "col_weights")

    core_solver = _make_solver(solver, max_iter, tol, step_size, seed, solver_options)
    threads = _resolve_threads(n_threads)
    logger = _print_progress if verbose else None

    results = _core.solve_path(
        np.asfortranarray(data),
        row_edges,
        row_w,
        col_edges,
        col_w,
        gamma_array.tolist(),
        core_solver,
        num_threads=threads,
        logger=logger,
    )
    info = {
        "solver": core_solver.name,
        "options": repr(core_solver.options),
        "n_threads": threads,
        "n_row_edges": int(len(row_edges)),
        "n_col_edges": int(len(col_edges)),
    }
    return BiclusterPath._from_core(results, data, row_names, col_names, info)


class ConvexBiclustering:
    """Scikit-learn style estimator for convex biclustering.

    All parameters are those of :func:`bicluster`. After :meth:`fit`:

    Attributes
    ----------
    path_ : BiclusterPath
        The full solution path.
    row_labels_, column_labels_ : ndarray
        Row and column cluster labels at the largest ``gamma``.
    n_row_clusters_, n_column_clusters_ : int
        Number of row and column clusters at the largest ``gamma``.
    """

    def __init__(
        self,
        gammas: Union[float, Sequence[float]] = (1.0, 10.0, 100.0),
        *,
        row_weights: WeightSpec = "knn",
        col_weights: WeightSpec = "knn",
        row_knn: int = 4,
        col_knn: int = 2,
        phi: float = 0.01,
        solver: str = "fasta",
        max_iter: int = 1000,
        tol: float = 1e-3,
        step_size: float = 1e-3,
        seed: int = 111,
        solver_options: Optional[Mapping[str, Any]] = None,
        n_threads: Optional[int] = 1,
        verbose: bool = False,
    ) -> None:
        self.gammas = gammas
        self.row_weights = row_weights
        self.col_weights = col_weights
        self.row_knn = row_knn
        self.col_knn = col_knn
        self.phi = phi
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.step_size = step_size
        self.seed = seed
        self.solver_options = solver_options
        self.n_threads = n_threads
        self.verbose = verbose

    @classmethod
    def _param_names(cls) -> List[str]:
        params = inspect.signature(cls.__init__).parameters
        return [name for name in params if name != "self"]

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Parameters of the estimator (scikit-learn protocol)."""
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> "ConvexBiclustering":
        """Sets parameters of the estimator (scikit-learn protocol)."""
        valid = set(self._param_names())
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"invalid parameter {name!r} for {type(self).__name__}")
            setattr(self, name, value)
        return self

    def fit(self, X, y=None) -> "ConvexBiclustering":
        """Computes the solution path of ``X``; ``y`` is ignored."""
        params = self.get_params()
        gammas = params.pop("gammas")
        self.path_ = bicluster(X, gammas, **params)
        last = self.path_[-1]
        self.row_labels_ = last.row_labels
        self.column_labels_ = last.col_labels
        self.n_row_clusters_ = last.n_row_clusters
        self.n_column_clusters_ = last.n_col_clusters
        return self

    def __repr__(self) -> str:
        defaults = {
            name: p.default for name, p in inspect.signature(type(self).__init__).parameters.items() if name != "self"
        }
        changed = [f"{k}={v!r}" for k, v in self.get_params().items() if not _same(v, defaults.get(k))]
        return f"{type(self).__name__}({', '.join(changed)})"


# --------------------------------------------------------------------------- helpers
def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:  # e.g. arrays
        return a is b


def _as_data_matrix(X) -> Tuple[np.ndarray, Optional[List[Any]], Optional[List[Any]]]:
    if sp.issparse(X):
        raise TypeError("X must be a dense matrix; convert sparse input with X.toarray()")
    row_names = col_names = None
    if hasattr(X, "columns") and hasattr(X, "index") and hasattr(X, "to_numpy"):  # pandas.DataFrame
        row_names, col_names = list(X.index), list(X.columns)
        X = X.to_numpy()
    data = np.asarray(X, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"X must be a 2-D matrix, got shape {data.shape}")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"X must not be empty, got shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError("X contains NaN or infinite values; impute or remove them first")
    return data, row_names, col_names


def _as_gammas(gammas) -> np.ndarray:
    array = np.atleast_1d(np.asarray(gammas, dtype=np.float64))
    if array.ndim != 1 or array.size == 0:
        raise ValueError("gammas must be a non-empty 1-D sequence of numbers")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("gammas must be finite and non-negative")
    return np.sort(array, kind="stable")


def _resolve_weights(spec: WeightSpec, M: np.ndarray, k: int, phi: float, name: str):
    if isinstance(spec, str):
        if spec != "knn":
            raise ValueError(f"{name} must be 'knn', None, or a weight matrix; got {spec!r}")
        return gaussian_knn_weights(M, k, phi)
    return spec


def _make_solver(
    solver: str,
    max_iter: int,
    tol: float,
    step_size: float,
    seed: int,
    solver_options: Optional[Mapping[str, Any]],
):
    extra = dict(solver_options or {})
    if solver == "fasta":
        return _core.FastaSolver(_core.FastaOptions(max_iter=max_iter, tol=tol, seed=seed, **extra))
    if solver == "pgd":
        return _core.PgdSolver(_core.PgdOptions(max_iter=max_iter, tol=tol, step_size=step_size, **extra))
    raise ValueError(f"solver must be 'fasta' or 'pgd', got {solver!r}")


def _resolve_threads(n_threads: Optional[int]) -> int:
    if n_threads is None or n_threads == -1:
        return max(1, int(_core.build_info()["max_threads"]))
    n_threads = int(n_threads)
    if n_threads < 1:
        raise ValueError(f"n_threads must be a positive integer, None or -1; got {n_threads}")
    return n_threads


def _print_progress(message: str) -> None:
    print(f"[cvxbiclustr] {message}", file=sys.stdout, flush=True)
