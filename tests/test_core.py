"""Tests of the low-level extension module."""

import numpy as np
import pytest

from cvxbiclustr import _core


def _chain(n):
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64).reshape(-1, 2)
    return edges, np.ones(len(edges))


def test_build_info():
    info = _core.build_info()
    assert set(info) >= {"version", "blas", "openmp", "max_threads", "legacy_rng"}
    assert info["max_threads"] >= 1


def test_solve_path_returns_readonly_arrays():
    X = np.arange(12, dtype=float).reshape(3, 4)
    re, rw = _chain(3)
    ce, cw = _chain(4)
    (level,) = _core.solve_path(X, re, rw, ce, cw, [0.0], _core.FastaSolver())
    assert level.u.shape == (3, 4)
    np.testing.assert_array_equal(level.u, X)
    assert not level.u.flags.writeable
    assert level.row_membership.tolist() == [0, 1, 2]
    assert level.n_col_clusters == 4
    assert level.objective.ndim == 1


def test_logger_receives_one_message_per_level():
    X = np.random.default_rng(1).normal(size=(5, 4))
    re, rw = _chain(5)
    ce, cw = _chain(4)
    messages = []
    _core.solve_path(X, re, rw, ce, cw, [0.1, 1.0], _core.FastaSolver(), logger=messages.append)
    assert len(messages) == 2 and "gamma = 0.1" in messages[0]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(gammas=[1.0, 0.5]), "non-decreasing"),
        (dict(gammas=[-1.0]), "non-negative"),
        (dict(row_edges=np.array([[0, 7]])), "out of range"),
        (dict(row_edges=np.array([[1, 1]])), "self loop"),
        (dict(row_weights=np.array([-1.0])), "non-negative"),
        (dict(num_threads=0), "num_threads"),
    ],
)
def test_solve_path_validation(kwargs, message):
    args = dict(
        data=np.ones((3, 2)),
        row_edges=np.array([[0, 1]]),
        row_weights=np.array([1.0]),
        col_edges=np.empty((0, 2), dtype=np.int64),
        col_weights=np.empty(0),
        gammas=[1.0],
        solver=_core.FastaSolver(),
    )
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        _core.solve_path(**args)


def test_options_are_validated():
    with pytest.raises(ValueError):
        _core.FastaOptions(max_iter=0)
    with pytest.raises(ValueError):
        _core.PgdOptions(step_size=-1.0)
    opts = _core.FastaOptions(tol=1e-5, seed=3)
    assert opts.tol == 1e-5 and opts.seed == 3
    assert _core.FastaSolver(opts).options.seed == 3
    assert _core.PgdSolver().name == "pgd"
