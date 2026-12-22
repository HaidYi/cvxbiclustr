"""Example data sets shipped with cvxbiclustr.

=============  ===========  ===================================================
name           shape        description
=============  ===========  ===================================================
``president``  44 x 75      word usage of 44 U.S. presidents (75 stemmed words)
``lung100``    100 x 56     expression of 100 genes in 56 lung tissue samples
                            (carcinoid, colon metastasis, normal, small cell)
``lung500``    500 x 56     the same samples with 500 genes
=============  ===========  ===================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, NamedTuple

import numpy as np

from ._io import read_matrix_csv

__all__ = ["available_datasets", "dataset_path", "load_dataset", "Dataset"]

_FILES = {
    "president": "president.csv",
    "lung100": "lung100.csv",
    "lung500": "lung500.csv",
}


class Dataset(NamedTuple):
    data: np.ndarray
    row_names: List[Any]
    col_names: List[Any]


def available_datasets() -> List[str]:
    """Names accepted by :func:`load_dataset`."""
    return sorted(_FILES)


def dataset_path(name: str) -> Path:
    """Path of the CSV file of data set ``name``."""
    try:
        filename = _FILES[name]
    except KeyError:
        raise ValueError(f"unknown data set {name!r}; available: {available_datasets()}") from None
    here = Path(__file__).resolve().parent
    candidates = [
        here / "datasets" / filename,  # installed wheel
        here.parents[1] / "data" / filename,  # source checkout (editable install)
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"data file {filename!r} not found in {[str(c.parent) for c in candidates]}")


def load_dataset(name: str, as_frame: bool = True):
    """Loads an example data set.

    Parameters
    ----------
    name : str
        One of :func:`available_datasets`.
    as_frame : bool, default True
        Return a :class:`pandas.DataFrame`. Otherwise return a :class:`Dataset` named
        tuple ``(data, row_names, col_names)`` with a NumPy array.
    """
    if as_frame:
        import pandas as pd

        return pd.read_csv(dataset_path(name), index_col=0)
    return Dataset(*read_matrix_csv(dataset_path(name)))
