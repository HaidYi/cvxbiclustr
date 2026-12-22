"""Type stubs of the C++ extension module."""

from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt

__version__: str

class FastaOptions:
    max_iter: int
    tol: float
    adaptive: bool
    backtrack: bool
    stepsize_shrink: float
    window: int
    max_backtracks: int
    eps_r: float
    eps_n: float
    seed: int
    def __init__(
        self,
        *,
        max_iter: int = 1000,
        tol: float = 1e-3,
        adaptive: bool = True,
        backtrack: bool = True,
        stepsize_shrink: float = 0.2,
        window: int = 10,
        max_backtracks: int = 20,
        eps_r: float = 1e-8,
        eps_n: float = 1e-8,
        seed: int = 111,
    ) -> None: ...

class PgdOptions:
    max_iter: int
    tol: float
    step_size: float
    def __init__(self, *, max_iter: int = 1000, tol: float = 1e-3, step_size: float = 1e-3) -> None: ...

class DualSolver:
    @property
    def name(self) -> str: ...

class FastaSolver(DualSolver):
    def __init__(self, options: FastaOptions = ...) -> None: ...
    @property
    def options(self) -> FastaOptions: ...

class PgdSolver(DualSolver):
    def __init__(self, options: PgdOptions = ...) -> None: ...
    @property
    def options(self) -> PgdOptions: ...

class LevelResult:
    gamma: float
    n_rows: int
    n_cols: int
    iterations: int
    step_size: float
    seconds: float
    @property
    def u(self) -> npt.NDArray[np.float64]: ...
    @property
    def row_membership(self) -> npt.NDArray[np.int64]: ...
    @property
    def col_membership(self) -> npt.NDArray[np.int64]: ...
    @property
    def n_row_clusters(self) -> int: ...
    @property
    def n_col_clusters(self) -> int: ...
    @property
    def objective(self) -> npt.NDArray[np.float64]: ...

def solve_path(
    data: npt.ArrayLike,
    row_edges: npt.ArrayLike,
    row_weights: npt.ArrayLike,
    col_edges: npt.ArrayLike,
    col_weights: npt.ArrayLike,
    gammas: Sequence[float],
    solver: Union[FastaSolver, PgdSolver],
    *,
    num_threads: int = 1,
    logger: Optional[Callable[[str], None]] = None,
) -> List[LevelResult]: ...

def build_info() -> Dict[str, Union[str, bool, int]]: ...
