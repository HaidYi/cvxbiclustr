"""The convex biclustering solution path and its post-processing.

A :class:`BiclusterPath` holds one :class:`PathLevel` per value of ``gamma``. Because the
problems are solved with compression, the solution at level ``k`` is computed on the
row/column clusters of level ``k - 1``; this module maps everything back to the original
rows and columns, builds hierarchical trees (SciPy linkage matrices) from the nested
clusterings, and exports the JSON format of cvxclustr 0.3 / the COBRAC web server.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union, overload

import numpy as np

__all__ = ["PathLevel", "BiclusterPath"]

_HEIGHTS = ("rank", "gamma")


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False, repr=False)
class PathLevel:
    """Solution of the convex biclustering problem for one value of ``gamma``.

    Attributes
    ----------
    gamma : float
        Penalty parameter of this level.
    U_compressed : ndarray of shape (n_row_groups, n_col_groups)
        Solution of the compressed problem solved at this level, whose rows (columns)
        are the row (column) clusters of the previous level.
    row_index, col_index : int ndarray of shape (n_rows,) and (n_cols,)
        Row (column) of ``U_compressed`` representing each original row (column).
    row_membership, col_membership : int ndarray of shape (n_row_groups,) and (n_col_groups,)
        Cluster of each row (column) of ``U_compressed`` after the fusions found at this level.
    row_labels, col_labels : int ndarray of shape (n_rows,) and (n_cols,)
        Cluster label of every original row (column) at this level. Labels are numbered
        in order of first appearance.
    n_iter : int
        Solver iterations.
    step_size : float
        Final step size of the solver.
    objective : ndarray
        Dual objective value per iteration.
    time : float
        Wall-clock seconds spent on this level.
    """

    gamma: float
    U_compressed: np.ndarray
    row_index: np.ndarray
    col_index: np.ndarray
    row_membership: np.ndarray
    col_membership: np.ndarray
    row_labels: np.ndarray
    col_labels: np.ndarray
    n_iter: int
    step_size: float
    objective: np.ndarray
    time: float

    @property
    def n_row_clusters(self) -> int:
        """Number of row clusters at this level."""
        return int(self.row_membership.max()) + 1

    @property
    def n_col_clusters(self) -> int:
        """Number of column clusters at this level."""
        return int(self.col_membership.max()) + 1

    @property
    def U(self) -> np.ndarray:
        """Biclustered estimate of the data, shape (n_rows, n_cols).

        ``U_compressed`` expanded to the original rows and columns (computed on access).
        """
        return self.U_compressed[np.ix_(self.row_index, self.col_index)]

    def __repr__(self) -> str:
        return (
            f"PathLevel(gamma={self.gamma:g}, row_clusters={self.n_row_clusters}, "
            f"col_clusters={self.n_col_clusters}, n_iter={self.n_iter})"
        )


class BiclusterPath(Sequence[PathLevel]):
    """Solution path of convex biclustering: one :class:`PathLevel` per ``gamma``.

    Behaves as a read-only sequence of levels sorted by increasing ``gamma``.
    Usually obtained from :func:`cvxbiclustr.bicluster`.
    """

    def __init__(
        self,
        levels: Sequence[PathLevel],
        data: np.ndarray,
        row_names: Optional[Sequence[Any]] = None,
        col_names: Optional[Sequence[Any]] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._levels: Tuple[PathLevel, ...] = tuple(levels)
        self._data = _readonly(np.array(data, dtype=np.float64))
        n_rows, n_cols = self._data.shape
        self._row_names = _name_list(row_names, n_rows, "row_names")
        self._col_names = _name_list(col_names, n_cols, "col_names")
        self.info: Dict[str, Any] = dict(info or {})

    @classmethod
    def _from_core(cls, results, data, row_names=None, col_names=None, info=None) -> "BiclusterPath":
        """Builds the path from the raw per-level results of the C++ core."""
        n_rows, n_cols = data.shape
        row_index = _readonly(np.arange(n_rows, dtype=np.int64))
        col_index = _readonly(np.arange(n_cols, dtype=np.int64))
        levels = []
        for r in results:
            row_membership = _readonly(np.array(r.row_membership, dtype=np.int64))
            col_membership = _readonly(np.array(r.col_membership, dtype=np.int64))
            row_labels = _readonly(row_membership[row_index])
            col_labels = _readonly(col_membership[col_index])
            levels.append(
                PathLevel(
                    gamma=float(r.gamma),
                    U_compressed=_readonly(np.array(r.u, dtype=np.float64)),
                    row_index=row_index,
                    col_index=col_index,
                    row_membership=row_membership,
                    col_membership=col_membership,
                    row_labels=row_labels,
                    col_labels=col_labels,
                    n_iter=int(r.iterations),
                    step_size=float(r.step_size),
                    objective=_readonly(np.array(r.objective, dtype=np.float64)),
                    time=float(r.seconds),
                )
            )
            row_index, col_index = row_labels, col_labels
        return cls(levels, data, row_names, col_names, info)

    # ------------------------------------------------------------------ sequence
    @overload
    def __getitem__(self, index: int) -> PathLevel: ...

    @overload
    def __getitem__(self, index: slice) -> Tuple[PathLevel, ...]: ...

    def __getitem__(self, index):
        return self._levels[index]

    def __len__(self) -> int:
        return len(self._levels)

    def __iter__(self) -> Iterator[PathLevel]:
        return iter(self._levels)

    # ---------------------------------------------------------------- accessors
    @property
    def levels(self) -> Tuple[PathLevel, ...]:
        """The levels of the path, by increasing ``gamma``."""
        return self._levels

    @property
    def gammas(self) -> np.ndarray:
        """The penalty parameters of the levels."""
        return np.array([level.gamma for level in self._levels])

    @property
    def data(self) -> np.ndarray:
        """The (read-only) input data matrix."""
        return self._data

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the input data matrix."""
        return self._data.shape

    @property
    def row_names(self) -> Optional[List[Any]]:
        return self._row_names

    @property
    def col_names(self) -> Optional[List[Any]]:
        return self._col_names

    @property
    def n_row_clusters(self) -> np.ndarray:
        """Number of row clusters at every level."""
        return np.array([level.n_row_clusters for level in self._levels], dtype=np.int64)

    @property
    def n_col_clusters(self) -> np.ndarray:
        """Number of column clusters at every level."""
        return np.array([level.n_col_clusters for level in self._levels], dtype=np.int64)

    @property
    def row_labels(self) -> np.ndarray:
        """Row cluster labels, shape (n_levels, n_rows)."""
        return np.array([level.row_labels for level in self._levels], dtype=np.int64)

    @property
    def col_labels(self) -> np.ndarray:
        """Column cluster labels, shape (n_levels, n_cols)."""
        return np.array([level.col_labels for level in self._levels], dtype=np.int64)

    def find(self, gamma: float) -> int:
        """Index of the level whose ``gamma`` equals ``gamma`` (up to rounding)."""
        matches = np.flatnonzero(np.isclose(self.gammas, gamma, rtol=1e-9, atol=0.0))
        if matches.size == 0:
            raise KeyError(f"gamma={gamma!r} is not on the path; available: {self.gammas.tolist()}")
        return int(matches[0])

    # -------------------------------------------------------------------- trees
    def row_linkage(self, height: str = "rank") -> np.ndarray:
        """Hierarchical tree of the rows as a SciPy linkage matrix.

        Rows fused at level ``k`` are merged at height ``k + 1`` (``height="rank"``) or
        at ``gamma_k`` (``height="gamma"``). Clusters that are still separate at the
        largest ``gamma`` are joined at an artificial root above the last level.

        The result can be passed to :func:`scipy.cluster.hierarchy.dendrogram`.
        """
        return _linkage(self.shape[0], [lvl.row_membership for lvl in self._levels], self._heights(height))

    def col_linkage(self, height: str = "rank") -> np.ndarray:
        """Hierarchical tree of the columns as a SciPy linkage matrix (see :meth:`row_linkage`)."""
        return _linkage(self.shape[1], [lvl.col_membership for lvl in self._levels], self._heights(height))

    def row_tree(self) -> Dict[str, Any]:
        """Row tree as nested ``{"name", "children"}`` dicts (D3 / cvxclustr 0.3 format)."""
        return _d3_tree([lvl.row_membership for lvl in self._levels], self.gammas)

    def col_tree(self) -> Dict[str, Any]:
        """Column tree as nested ``{"name", "children"}`` dicts (D3 / cvxclustr 0.3 format)."""
        return _d3_tree([lvl.col_membership for lvl in self._levels], self.gammas)

    def _heights(self, height: str) -> Tuple[np.ndarray, float]:
        if height not in _HEIGHTS:
            raise ValueError(f"height must be one of {_HEIGHTS}, got {height!r}")
        if height == "rank":
            levels = np.arange(1, len(self) + 1, dtype=np.float64)
            return levels, float(len(self) + 1)
        gammas = self.gammas
        top = gammas[-1] if len(gammas) else 0.0
        return gammas, top * 1.25 if top > 0 else 1.0

    # ------------------------------------------------------------------- export
    def to_dict(self) -> Dict[str, Any]:
        """The path in the JSON layout of cvxclustr 0.3 and the COBRAC web server.

        Keys: ``rowJSON``/``colJSON`` (trees), ``rowName``/``colName``, ``matrix0``
        (the data) and ``matrix<gamma>`` (the biclustered estimate at every gamma).
        """
        n_rows, n_cols = self.shape
        result: Dict[str, Any] = {
            "rowJSON": self.row_tree(),
            "colJSON": self.col_tree(),
            "rowName": self._row_names if self._row_names is not None else list(range(n_rows)),
            "colName": self._col_names if self._col_names is not None else list(range(n_cols)),
            "matrix0": self._data.tolist(),
        }
        for level in self._levels:
            result[f"matrix{_legacy_gamma(level.gamma)}"] = level.U.tolist()
        return result

    def to_json(self, path: Optional[Union[str, os.PathLike]] = None, **kwargs: Any) -> Optional[str]:
        """Serializes :meth:`to_dict` to ``path`` (or returns the JSON string if ``path`` is None)."""
        if path is None:
            return json.dumps(self.to_dict(), **kwargs)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, **kwargs)
        return None

    def to_frame(self):
        """Per-level summary as a :class:`pandas.DataFrame` (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(self._summary_columns())

    def _summary_columns(self) -> Dict[str, list]:
        return {
            "gamma": [lvl.gamma for lvl in self._levels],
            "n_row_clusters": [lvl.n_row_clusters for lvl in self._levels],
            "n_col_clusters": [lvl.n_col_clusters for lvl in self._levels],
            "n_iter": [lvl.n_iter for lvl in self._levels],
            "time": [lvl.time for lvl in self._levels],
        }

    def __repr__(self) -> str:
        n_rows, n_cols = self.shape
        lines = [f"BiclusterPath(shape=({n_rows}, {n_cols}), n_levels={len(self)})"]
        lines.append(f"  {'gamma':>10}  {'row clusters':>12}  {'col clusters':>12}  {'iters':>6}  {'time [s]':>9}")
        for lvl in self._levels:
            lines.append(
                f"  {lvl.gamma:>10g}  {lvl.n_row_clusters:>12d}  {lvl.n_col_clusters:>12d}"
                f"  {lvl.n_iter:>6d}  {lvl.time:>9.4f}"
            )
        return "\n".join(lines)


def _name_list(names: Optional[Sequence[Any]], n: int, what: str) -> Optional[List[Any]]:
    if names is None:
        return None
    out = [name.item() if isinstance(name, np.generic) else name for name in names]
    if len(out) != n:
        raise ValueError(f"{what} has {len(out)} entries, expected {n}")
    return out


def _legacy_gamma(gamma: float) -> float:
    # cvxclustr 0.3 wrote gamma with printf("%g") and read it back as a float.
    return float(f"{gamma:g}")


def _linkage(n_leaves: int, memberships: Sequence[np.ndarray], heights: Tuple[np.ndarray, float]) -> np.ndarray:
    """SciPy linkage matrix of the nested clusterings given by the per-level memberships."""
    level_heights, root_height = heights
    rows: List[Tuple[int, int, float, int]] = []
    sizes = [1] * n_leaves
    node_of_group = list(range(n_leaves))  # tree node of every current group

    def merge(a: int, b: int, height: float) -> int:
        sizes.append(sizes[a] + sizes[b])
        rows.append((min(a, b), max(a, b), height, sizes[-1]))
        return n_leaves + len(rows) - 1

    for membership, height in zip(memberships, level_heights):
        n_clusters = int(membership.max()) + 1 if len(membership) else 0
        node_of_cluster: List[int] = [-1] * n_clusters
        for group, cluster in enumerate(membership.tolist()):
            node = node_of_group[group]
            current = node_of_cluster[cluster]
            node_of_cluster[cluster] = node if current < 0 else merge(current, node, float(height))
        node_of_group = node_of_cluster

    # Join the clusters that are still separate at the end of the path.
    root = node_of_group[0] if node_of_group else -1
    for node in node_of_group[1:]:
        root = merge(root, node, root_height)

    if not rows:
        return np.empty((0, 4), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


def _d3_tree(memberships: Sequence[np.ndarray], gammas: np.ndarray) -> Dict[str, Any]:
    """Nested-dict tree in the format of cvxclustr 0.3 (``postprocessing.create_tree``).

    Internal nodes are named ``"<cluster>_<gamma>"`` and leaves by the original index.
    """
    tree: Dict[int, Dict[str, Any]] = {}
    for level, (membership, gamma) in enumerate(zip(memberships, gammas)):
        tag = _legacy_gamma(float(gamma))
        new_tree: Dict[int, Dict[str, Any]] = {}
        for child, parent in enumerate(membership.tolist()):
            node = new_tree.get(parent)
            if node is None:
                node = new_tree[parent] = {"name": [f"{parent}_{tag}"], "children": []}
            node["children"].append({"name": [child]} if level == 0 else tree[child])
        tree = new_tree
    return {"name": "root", "children": list(tree.values())}
