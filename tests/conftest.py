import numpy as np
import pytest

import cvxbiclustr as cb


@pytest.fixture(scope="session")
def checkerboard():
    """A noisy 3 x 2 checkerboard (30 x 20) with known row and column groups."""
    rng = np.random.default_rng(0)
    row_groups = np.repeat(np.arange(3), 10)
    col_groups = np.repeat(np.arange(2), 10)
    means = np.array([[-3.0, 2.0], [0.0, -2.0], [3.0, 1.0]])
    X = means[np.ix_(row_groups, col_groups)] + 0.3 * rng.normal(size=(30, 20))
    perm_r, perm_c = rng.permutation(30), rng.permutation(20)
    return X[np.ix_(perm_r, perm_c)], row_groups[perm_r], col_groups[perm_c]


@pytest.fixture(scope="session")
def president():
    return cb.datasets.load_dataset("president")


@pytest.fixture(scope="session")
def president_path(president):
    return cb.bicluster(president, [3, 5, 10, 20, 50, 100, 150, 200, 500, 1000], row_knn=4, col_knn=2)
