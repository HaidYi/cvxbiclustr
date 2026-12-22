"""cvxbiclustr: fast convex biclustering with problem compression (COBRAC).

The numerical work is done by a C++/OpenMP core (``cvxbiclustr._core``); this package
provides the NumPy/SciPy interface, weight construction, trees and plots.

Quick start::

    import cvxbiclustr as cb

    X = cb.datasets.load_dataset("president")      # pandas DataFrame
    path = cb.bicluster(X, gammas=[3, 5, 10, 20, 50, 100, 200, 500, 1000])
    print(path)                                     # clusters per gamma
    level = path[4]
    level.row_labels, level.col_labels, level.U     # labels and biclustered matrix

    from cvxbiclustr import plotting
    plotting.clustermap(path, level=4)              # heatmap with dendrograms

Reference: H. Yi, L. Huang, G. Mishne, E. C. Chi, "COBRAC: a fast implementation of
convex biclustering with compression", Bioinformatics 37(20), 2021.
"""

from . import datasets
from ._core import FastaOptions, PgdOptions, build_info
from ._core import __version__ as __version__
from .api import ConvexBiclustering, bicluster
from .path import BiclusterPath, PathLevel
from .weights import gaussian_knn_weights, weights_to_edges

__all__ = [
    "bicluster",
    "ConvexBiclustering",
    "BiclusterPath",
    "PathLevel",
    "gaussian_knn_weights",
    "weights_to_edges",
    "FastaOptions",
    "PgdOptions",
    "build_info",
    "datasets",
    "plotting",
    "__version__",
]


def __getattr__(name: str):
    # matplotlib is optional: import the plotting module on first access only.
    if name == "plotting":
        import importlib

        return importlib.import_module(".plotting", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
