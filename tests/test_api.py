"""Tests of bicluster() and ConvexBiclustering."""

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import cvxbiclustr as cb


def test_recovers_checkerboard(checkerboard):
    X, rows, cols = checkerboard
    path = cb.bicluster(X, [0.5, 2, 5, 10, 20], row_knn=5, col_knn=5, tol=1e-5, max_iter=5000)
    counts = list(zip(path.n_row_clusters, path.n_col_clusters))
    hit = [k for k, c in enumerate(counts) if c == (3, 2)]
    assert hit, f"3 x 2 biclusters not found on the path: {counts}"
    level = path[hit[0]]
    assert adjusted_rand_score(rows, level.row_labels) == 1.0
    assert adjusted_rand_score(cols, level.col_labels) == 1.0


def test_limits(checkerboard):
    X, _, _ = checkerboard
    # Complete graphs: kNN graphs of well-separated groups are disconnected, and rows in
    # different components can never fuse.
    complete = lambda n: np.ones((n, n)) - np.eye(n)  # noqa: E731
    path = cb.bicluster(X, [0.0, 1e4], row_weights=complete(X.shape[0]), col_weights=complete(X.shape[1]),
                        tol=1e-6, max_iter=10000)
    np.testing.assert_allclose(path[0].U, X, atol=1e-12)
    assert path[0].n_row_clusters == X.shape[0] and path[0].n_col_clusters == X.shape[1]
    assert path[1].n_row_clusters == 1 and path[1].n_col_clusters == 1
    np.testing.assert_allclose(path[1].U, X.mean(), atol=1e-6)


def test_path_structure(president_path, president):
    path = president_path
    assert len(path) == 10 and np.all(np.diff(path.gammas) > 0)
    n_rows, n_cols = president.shape
    for prev, level in zip(path, path[1:]):
        # Level k is solved on the clusters of level k - 1 ...
        assert level.U_compressed.shape == (prev.n_row_clusters, prev.n_col_clusters)
        np.testing.assert_array_equal(level.row_index, prev.row_labels)
        # ... so clusterings are nested.
        for c in np.unique(prev.row_labels):
            assert len(np.unique(level.row_labels[prev.row_labels == c])) == 1
    for level in path:
        assert level.U.shape == (n_rows, n_cols)
        assert level.row_labels.shape == (n_rows,) and level.col_labels.shape == (n_cols,)
        assert not level.U_compressed.flags.writeable
    assert path.row_names == list(president.index) and path.col_names == list(president.columns)
    assert path.row_labels.shape == (10, n_rows)


def test_gammas_are_sorted(checkerboard):
    X, _, _ = checkerboard
    assert cb.bicluster(X, [10, 1, 5]).gammas.tolist() == [1.0, 5.0, 10.0]
    assert cb.bicluster(X, 3.0).gammas.tolist() == [3.0]


def test_results_do_not_depend_on_threads(president):
    gammas = [3, 10, 50]
    one = cb.bicluster(president, gammas, n_threads=1)
    many = cb.bicluster(president, gammas, n_threads=4)
    again = cb.bicluster(president, gammas, n_threads=None)
    for a, b, c in zip(one, many, again):
        np.testing.assert_array_equal(a.U_compressed, b.U_compressed)
        np.testing.assert_array_equal(a.U_compressed, c.U_compressed)
        assert a.n_iter == b.n_iter == c.n_iter


def test_explicit_weights_match_knn(checkerboard):
    X, _, _ = checkerboard
    Wr = cb.gaussian_knn_weights(X, 4)
    Wc = cb.gaussian_knn_weights(X.T, 3)
    auto = cb.bicluster(X, [1, 10], row_knn=4, col_knn=3)
    sparse = cb.bicluster(X, [1, 10], row_weights=Wr, col_weights=Wc)
    dense = cb.bicluster(X, [1, 10], row_weights=Wr.toarray(), col_weights=sp.coo_matrix(Wc))
    for a, b, c in zip(auto, sparse, dense):
        np.testing.assert_array_equal(a.U_compressed, b.U_compressed)
        np.testing.assert_array_equal(a.U_compressed, c.U_compressed)


def test_one_sided_clustering(checkerboard):
    X, _, cols = checkerboard
    path = cb.bicluster(X, [1, 10, 100], row_weights=None)
    assert np.all(path.n_row_clusters == X.shape[0])  # rows are never fused
    assert path[-1].n_col_clusters < X.shape[1]
    with pytest.raises(ValueError, match="at least one"):
        cb.bicluster(X, [1], row_weights=None, col_weights=None)


def test_pgd_agrees_with_fasta():
    X = np.random.default_rng(3).normal(size=(8, 6))
    fasta = cb.bicluster(X, [0.5], tol=1e-10, max_iter=20000)
    pgd = cb.bicluster(X, [0.5], solver="pgd", step_size=0.05, tol=1e-10, max_iter=200000)
    np.testing.assert_allclose(pgd[0].U, fasta[0].U, atol=1e-6)


def test_solver_options_and_seed(president):
    a = cb.bicluster(president, [10], seed=1)
    b = cb.bicluster(president, [10], seed=1, solver_options={"window": 10})
    np.testing.assert_array_equal(a[0].U, b[0].U)
    with pytest.raises(TypeError):
        cb.bicluster(president, [10], solver_options={"no_such_option": 1})


@pytest.mark.parametrize(
    "X, kwargs, error",
    [
        (np.ones(5), {}, ValueError),
        (np.array([[1.0, np.nan], [0.0, 1.0]]), {}, ValueError),
        (np.ones((3, 3)), {"gammas": [-1]}, ValueError),
        (np.ones((3, 3)), {"solver": "admm"}, ValueError),
        (np.ones((3, 3)), {"n_threads": 0}, ValueError),
        (np.ones((3, 3)), {"row_weights": "gaussian"}, ValueError),
        (np.ones((3, 3)), {"row_weights": np.ones((2, 2))}, ValueError),
        (sp.eye(3), {}, TypeError),
    ],
)
def test_invalid_input(X, kwargs, error):
    kwargs.setdefault("gammas", [1.0])
    with pytest.raises(error):
        cb.bicluster(X, **kwargs)


def test_estimator(checkerboard):
    X, _, _ = checkerboard
    model = cb.ConvexBiclustering(gammas=[1, 10, 1000], tol=1e-4)
    assert model.fit(X) is model
    assert model.row_labels_.shape == (X.shape[0],)
    assert model.column_labels_.shape == (X.shape[1],)
    assert model.n_row_clusters_ == model.path_[-1].n_row_clusters
    assert model.get_params()["tol"] == 1e-4
    model.set_params(tol=1e-3)
    assert model.tol == 1e-3 and "tol" not in repr(model)
    with pytest.raises(ValueError):
        model.set_params(nope=1)
