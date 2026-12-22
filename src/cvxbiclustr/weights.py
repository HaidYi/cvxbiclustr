"""Fusion weights for convex biclustering.

The penalty of the convex biclustering problem is a weighted sum of norms of differences
between pairs of rows (and pairs of columns). Sparse weights that only connect nearby rows
(columns) are both statistically better and much faster to optimize; the default choice is
a Gaussian kernel restricted to k nearest neighbours [Chi, Allen & Baraniuk, 2017].
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.sparse as sp

__all__ = ["gaussian_knn_weights", "weights_to_edges"]

# Number of distance-matrix entries computed at once (bounds the memory of large inputs).
_BLOCK_ENTRIES = 1 << 24


def gaussian_knn_weights(X, k: int, phi: float = 0.01) -> sp.csr_matrix:
    """Gaussian-kernel k-nearest-neighbour weights between the rows of ``X``.

    For every row ``i`` the weights ``exp(-phi * ||x_i - x_j||^2)`` of its ``k`` nearest
    neighbours ``j`` are kept and all others are set to zero; the result is then
    symmetrized as ``(W + W.T) / 2``.  Use ``gaussian_knn_weights(X.T, k)`` for the weights
    between columns.

    This reproduces the weights of cvxclustr 0.3 (``kernel_weight`` + ``knn_weight``).

    Parameters
    ----------
    X : array_like of shape (n, d)
        Observations in rows.
    k : int
        Number of nearest neighbours (``k >= 0``; ``k = 0`` gives an empty graph).
    phi : float, default 0.01
        Non-negative scale of the Gaussian kernel.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (n, n)
        Symmetric weight matrix with an empty diagonal.
    """
    # Keep the memory layout of the input: BLAS may round differently for C and Fortran
    # ordered operands, and the reference implementation worked on the array as given.
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be a 2-D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain NaN or infinite values")
    k = int(k)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if not np.isfinite(phi) or phi < 0:
        raise ValueError(f"phi must be finite and non-negative, got {phi}")

    n = X.shape[0]
    sq_norms = np.einsum("ij,ij->i", X, X)
    keep = min(k + 1, n)  # the k largest weights plus the point itself
    block = max(1, min(n, _BLOCK_ENTRIES // max(n, 1)))

    rows, cols, vals = [], [], []
    for start in range(0, n, block):
        stop = min(start + block, n)
        # Squared distances, computed as in sklearn.metrics.pairwise.euclidean_distances
        # followed by squaring (to match cvxclustr 0.3 bit for bit).
        d2 = -2.0 * (X[start:stop] @ X.T)
        d2 += sq_norms[start:stop, None]
        d2 += sq_norms[None, :]
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(stop - start), np.arange(start, stop)] = 0.0
        w = np.exp(-phi * np.sqrt(d2) ** 2)

        # Indices of the `keep` largest weights per row: the last entries of an argsort,
        # exactly as the reference implementation (ties are broken the same way).
        top = np.argsort(w, axis=1)[:, n - keep :]
        block_rows = np.repeat(np.arange(start, stop), keep)
        block_cols = top.ravel()
        off_diagonal = block_rows != block_cols
        block_rows, block_cols = block_rows[off_diagonal], block_cols[off_diagonal]
        rows.append(block_rows)
        cols.append(block_cols)
        vals.append(w[block_rows - start, block_cols])

    W = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    W = ((W + W.T) / 2.0).tocsr()
    W.eliminate_zeros()
    W.sort_indices()
    return W


def weights_to_edges(W, n: int, name: str = "weights") -> Tuple[np.ndarray, np.ndarray]:
    """Convert a weight matrix to the edge list used by the solver.

    Every stored, non-zero, off-diagonal entry ``W[i, j]`` becomes an edge ``(i, j)`` with
    weight ``W[i, j]``, in row-major order. A symmetric matrix therefore yields both
    ``(i, j)`` and ``(j, i)``, matching the convention (and the gamma scale) of cvxclustr 0.3.

    Parameters
    ----------
    W : array_like or scipy sparse matrix of shape (n, n), or None
        Non-negative weights. ``None`` gives no edges (no fusion along this dimension).
    n : int
        Expected number of rows/columns of ``W``.

    Returns
    -------
    edges : int64 array of shape (n_edges, 2)
    weights : float64 array of shape (n_edges,)
    """
    if W is None:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
    W = sp.csr_matrix(W, dtype=np.float64, copy=True)
    if W.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n}), got {W.shape}")
    W.sum_duplicates()
    W.sort_indices()
    if not np.all(np.isfinite(W.data)):
        raise ValueError(f"{name} must be finite")
    if np.any(W.data < 0):
        raise ValueError(f"{name} must be non-negative")
    coo = W.tocoo()
    mask = (coo.row != coo.col) & (coo.data > 0)
    edges = np.column_stack([coo.row[mask], coo.col[mask]]).astype(np.int64, copy=False)
    return edges, np.ascontiguousarray(coo.data[mask], dtype=np.float64)
