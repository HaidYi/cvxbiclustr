"""I/O helpers."""

from __future__ import annotations

import os
from typing import Any, List, Tuple, Union

import numpy as np


def read_matrix_csv(path: Union[str, os.PathLike]) -> Tuple[np.ndarray, List[Any], List[Any]]:
    """Reads a labelled matrix from a CSV file.

    The first row holds the column names and the first column the row names (the layout
    written by ``pandas.DataFrame.to_csv`` or R's ``write.csv``). The file is parsed with
    ``pandas.read_csv(path, index_col=0)``, exactly as cvxclustr 0.3 did, so the parsed
    values -- and therefore the results -- are identical.

    Returns
    -------
    data : float64 ndarray of shape (n_rows, n_cols)
    row_names, col_names : lists
    """
    import pandas as pd

    frame = pd.read_csv(path, index_col=0)
    non_numeric = [str(c) for c, dtype in frame.dtypes.items() if not np.issubdtype(dtype, np.number)]
    if non_numeric:
        raise ValueError(f"{path}: non-numeric columns {non_numeric[:5]}")
    # to_numpy() keeps pandas' (Fortran) memory layout, as the reference implementation.
    data = np.asarray(frame.to_numpy(), dtype=np.float64)
    return data, list(frame.index), list(frame.columns)
