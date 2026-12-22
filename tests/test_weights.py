import numpy as np
import pytest
import scipy.sparse as sp

import cvxbiclustr as cb
from cvxbiclustr import weights as weights_module


def test_knn_weights_properties():
    X = np.random.default_rng(0).normal(size=(25, 4))
    W = cb.gaussian_knn_weights(X, 3, phi=0.5)
    assert sp.issparse(W) and W.shape == (25, 25)
    assert abs(W - W.T).max() == 0  # symmetric
    assert W.diagonal().max() == 0
    # every row keeps (at least) its 3 nearest neighbours
    assert np.all(np.diff(W.indptr) >= 3)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    i, j = W.nonzero()
    full = np.exp(-0.5 * d2)
    # an entry is (w_ij + w_ji) / 2 where each side is present only if it was a neighbour
    assert np.all(W[i, j].A1 <= full[i, j] + 1e-12)
    assert np.all(W[i, j].A1 >= full[i, j] / 2 - 1e-12)


def test_knn_extremes():
    X = np.random.default_rng(1).normal(size=(6, 3))
    assert cb.gaussian_knn_weights(X, 0).nnz == 0
    assert cb.gaussian_knn_weights(X, 50).nnz == 6 * 5


def test_blocked_computation_matches(monkeypatch):
    X = np.random.default_rng(2).normal(size=(40, 5))
    full = cb.gaussian_knn_weights(X, 4)
    monkeypatch.setattr(weights_module, "_BLOCK_ENTRIES", 7 * 40)
    blocked = cb.gaussian_knn_weights(X, 4)
    np.testing.assert_array_equal(full.indices, blocked.indices)
    np.testing.assert_allclose(full.data, blocked.data, rtol=1e-12)


def test_knn_validation():
    with pytest.raises(ValueError):
        cb.gaussian_knn_weights(np.ones(3), 1)
    with pytest.raises(ValueError):
        cb.gaussian_knn_weights(np.ones((3, 2)), -1)
    with pytest.raises(ValueError):
        cb.gaussian_knn_weights(np.ones((3, 2)), 1, phi=-1)


def test_weights_to_edges():
    W = np.array([[5.0, 1.0, 0.0], [0.5, 0.0, 2.0], [0.0, 0.0, 0.0]])
    edges, w = cb.weights_to_edges(W, 3)
    assert edges.tolist() == [[0, 1], [1, 0], [1, 2]]  # row-major, no diagonal, no zeros
    assert w.tolist() == [1.0, 0.5, 2.0]
    edges, w = cb.weights_to_edges(None, 3)
    assert edges.shape == (0, 2) and w.shape == (0,)
    with pytest.raises(ValueError):
        cb.weights_to_edges(-W, 3)
    with pytest.raises(ValueError):
        cb.weights_to_edges(W, 4)
