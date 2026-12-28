#!/usr/bin/env python
"""Compare cvxbiclustr with the cvxclustr 0.3 reference implementation.

Build the reference first (see build_legacy.sh), then run

    python tools/legacy_check/compare_with_legacy.py --legacy <out>

Checks
------
weights   ``gaussian_knn_weights`` vs. the legacy ``kernel_weight`` + ``knn_weight``.
solver    The legacy binary (<out>/exact) and the new C++ core are run on identical inputs
          (data and weights written by the legacy preprocessing); the per-gamma solutions U,
          the row/column memberships and the iteration counts are compared.
pipeline  The legacy end-to-end script (cvxclustr.py + binary) and the new CLI are run on
          the same CSV file and their JSON outputs (trees, heatmaps) are compared.

Modes (picked from cvxbiclustr.build_info()["legacy_rng"])
-----
exact     cvxbiclustr built with -DCVXBICLUSTR_LEGACY_RNG=ON -DCMAKE_CXX_FLAGS=-ffp-contract=off,
          compared with <out>/exact: everything must be bitwise identical.
default   a regular build compared with the original build in <out>/src. FASTA's random
          step-size probe now comes from std::mt19937 instead of C rand(), so the iterates
          differ within the solver tolerance; agreement is reported (max |U| difference and
          adjusted Rand index of the clusterings per level).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.io import mmread

import cvxbiclustr as cb

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Case:
    name: str
    csv: str
    gammas: List[float]
    row_knn: int
    col_knn: int
    tol: float
    max_iter: int
    solver: str = "fasta"
    lr: float = 1e-3
    nthreads: int = 1
    legacy_nthreads: int = 1
    checks: tuple = ("weights", "solver", "pipeline")


# Parameters from the README and the benchmark scripts of cvxclustr 0.3.
CASES = [
    Case("president", "president.csv", [3, 5, 10, 20, 50, 100, 150, 200, 500, 1000], 4, 2, 1e-3, 1000),
    Case("lung100", "lung100.csv", [1, 10, 100, 1000], 3, 5, 1e-4, 10000),
    Case("lung500", "lung500.csv", [1, 10, 100, 1000], 3, 5, 1e-4, 10000),
    Case("tcga_breast", "tcga_breast.csv", [1, 10, 100, 1000, 5000, 10000], 3, 5, 1e-3, 10000),
    Case("checker", "checker.csv", [1, 10, 100, 1000, 10000], 5, 5, 1e-3, 10000),
    Case("checker_noisy", "checker_noisy.csv", [1, 10, 100, 1000, 10000], 5, 5, 1e-3, 10000),
    Case("potential2", "potential2.csv", [1, 10, 100, 1000, 10000], 5, 5, 1e-3, 10000),
    # Multi-threaded run of the new code against the single-threaded reference: results must
    # not depend on the number of threads. (The legacy code itself is not thread-invariant:
    # it let OpenBLAS split long dot products over its threads.)
    Case("lung500-4threads", "lung500.csv", [1, 10, 100, 1000], 3, 5, 1e-4, 10000, nthreads=4, checks=("solver",)),
    # Projected gradient: a single gamma (cvxclustr 0.3 ignored the multiplicities of the
    # compressed problem in PGD, which cvxbiclustr fixes, so only the first level matches).
    Case("president-pgd", "president.csv", [10], 4, 2, 1e-4, 2000, solver="pgd", lr=1e-3, checks=("solver",)),
]


@dataclass
class Report:
    rows: List[Dict[str, object]] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)

    def add(self, **row: object) -> None:
        self.rows.append(row)

    def fail(self, message: str) -> None:
        self.failures.append(message)
        print(f"  FAIL: {message}")


# ------------------------------------------------------------------ legacy helpers
def import_legacy(legacy_dir: Path):
    sys.path.insert(0, str(legacy_dir))
    try:
        import cvxclustr as legacy  # noqa: F401  (the legacy script, not this package)
        import postprocessing
    finally:
        sys.path.pop(0)
    return legacy, postprocessing


def parse_legacy_solution(path: Path) -> List[dict]:
    """Parses the text file written by cvxclustr_path (one block per gamma)."""
    levels: List[dict] = []
    lines = path.read_text().splitlines()
    current: Optional[dict] = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("gamma:"):
            current = {"gamma": float(line.split()[1]), "u": []}
        elif line.startswith("col_memship:"):
            current["col"] = np.array([int(float(v)) for v in lines[i + 1].split()])
            i += 1
        elif line.startswith("row_memship:"):
            current["row"] = np.array([int(float(v)) for v in lines[i + 1].split()])
            p, n = len(current["row"]), len(current["col"])
            current["u"] = np.array(current["u"], dtype=np.float64).reshape(n, p).T  # column-major
            levels.append(current)
            i += 1
        elif line and current is not None:
            current["u"].append(float(line))
        i += 1
    return levels


def legacy_inputs(legacy, case: Case, workdir: Path):
    """Data and weight files exactly as cvxclustr.py prepares them."""
    from scipy.io import mmwrite

    data, col_names, row_names = legacy._read_matrix(REPO / "data" / case.csv)
    data_file = workdir / "data.mtx"
    mmwrite(str(data_file), data)
    row_wts, col_wts = legacy.kernel_weight(data)
    row_wts = legacy.knn_weight(row_wts, case.row_knn)
    col_wts = legacy.knn_weight(col_wts, case.col_knn)
    col_file, row_file = legacy.write_wts_file(str(workdir), col_wts, row_wts)
    return data, data_file, Path(row_file), Path(col_file)


# ----------------------------------------------------------------------- checks
def check_weights(legacy, case: Case, report: Report) -> None:
    data, _, _ = legacy._read_matrix(REPO / "data" / case.csv)
    row_ref, col_ref = legacy.kernel_weight(data)
    row_ref = legacy.knn_weight(row_ref, case.row_knn).tocsr()
    col_ref = legacy.knn_weight(col_ref, case.col_knn).tocsr()
    row_new = cb.gaussian_knn_weights(data, case.row_knn)
    col_new = cb.gaussian_knn_weights(data.T, case.col_knn)
    for what, ref, new in (("row", row_ref, row_new), ("col", col_ref, col_new)):
        ref.sort_indices()
        same_pattern = (
            ref.nnz == new.nnz and np.array_equal(ref.indptr, new.indptr) and np.array_equal(ref.indices, new.indices)
        )
        max_diff = float(np.max(np.abs(ref.data - new.data))) if same_pattern else float("nan")
        identical = same_pattern and np.array_equal(ref.data, new.data)
        report.add(case=case.name, check=f"weights:{what}", nnz=ref.nnz, identical=identical, max_abs_diff=max_diff)
        if not same_pattern:
            report.fail(f"{case.name}: {what} weight sparsity patterns differ")


def expand(levels: List[dict], n_rows: int, n_cols: int):
    """Full-size U and labels of every level from per-level memberships (as BiclusterPath)."""
    row_index, col_index = np.arange(n_rows), np.arange(n_cols)
    out = []
    for lvl in levels:
        out.append((lvl["u"][np.ix_(row_index, col_index)], lvl["row"][row_index], lvl["col"][col_index]))
        row_index, col_index = lvl["row"][row_index], lvl["col"][col_index]
    return out


def check_solver(legacy_dir: Path, legacy, case: Case, report: Report, exact: bool, workdir: Path) -> None:
    from sklearn.metrics import adjusted_rand_score

    data, data_file, row_file, col_file = legacy_inputs(legacy, case, workdir)
    solution = workdir / "soln.txt"
    cmd = [
        str(legacy_dir / "exact" / "cvxclustr_path"),
        "-C",
        str(col_file),
        "-R",
        str(row_file),
        "-g",
        ",".join(str(float(g)) for g in sorted(case.gammas)),
        "-m",
        str(case.max_iter),
        "-p",
        str(case.legacy_nthreads),
        "-t",
        str(case.tol),
        "-s",
        case.solver,
        "-l",
        str(case.lr),
        "-v",
        "-o",
        str(solution),
        str(data_file),
    ]
    start = time.perf_counter()
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    legacy_time = time.perf_counter() - start
    legacy_levels = parse_legacy_solution(solution)
    legacy_iters = [int(v) for v in re.findall(r"iterations[ =:]+(\d+)", out)]

    # Identical inputs for the new implementation: read back the very same files.
    X = np.asarray(mmread(str(data_file)), dtype=np.float64)
    W_rows, W_cols = mmread(str(row_file)), mmread(str(col_file))
    start = time.perf_counter()
    path = cb.bicluster(
        X,
        case.gammas,
        row_weights=W_rows,
        col_weights=W_cols,
        solver=case.solver,
        max_iter=case.max_iter,
        tol=case.tol,
        step_size=case.lr,
        n_threads=case.nthreads,
    )
    new_time = time.perf_counter() - start

    if len(path) != len(legacy_levels):
        report.fail(f"{case.name}: {len(legacy_levels)} legacy levels vs {len(path)} new levels")
        return
    scale = float(np.abs(X).max())
    full = expand(legacy_levels, *X.shape)
    for k, (ref, lvl, (U_ref, rows_ref, cols_ref)) in enumerate(zip(legacy_levels, path, full)):
        same_shape = ref["u"].shape == lvl.U_compressed.shape
        same_clusters = (
            same_shape
            and np.array_equal(ref["row"], lvl.row_membership)
            and np.array_equal(ref["col"], lvl.col_membership)
        )
        identical = same_shape and np.array_equal(ref["u"], lvl.U_compressed)
        rel_diff = float(np.max(np.abs(U_ref - lvl.U))) / scale
        ari = (
            round(adjusted_rand_score(rows_ref, lvl.row_labels), 4),
            round(adjusted_rand_score(cols_ref, lvl.col_labels), 4),
        )
        iters_ref = legacy_iters[k] if case.solver == "fasta" and k < len(legacy_iters) else None
        report.add(
            case=case.name,
            check="solver",
            gamma=lvl.gamma,
            shape=lvl.U_compressed.shape,
            clusters=(lvl.n_row_clusters, lvl.n_col_clusters),
            legacy_clusters=(len(set(rows_ref)), len(set(cols_ref))),
            same_clusters=same_clusters,
            ari=ari,
            iters=(iters_ref, lvl.n_iter),
            identical=identical,
            max_rel_U_diff=rel_diff,
        )
        if exact:
            if not same_clusters:
                report.fail(f"{case.name} gamma={lvl.gamma:g}: clusterings differ")
            elif not identical:
                report.fail(f"{case.name} gamma={lvl.gamma:g}: U differs (max rel diff = {rel_diff:.3g})")
            elif iters_ref is not None and iters_ref != lvl.n_iter:
                report.fail(f"{case.name} gamma={lvl.gamma:g}: iterations {iters_ref} vs {lvl.n_iter}")
    report.add(case=case.name, check="solver-time", legacy_s=round(legacy_time, 3), new_s=round(new_time, 3))


def check_pipeline(legacy_dir: Path, case: Case, report: Report, exact: bool, workdir: Path) -> None:
    csv = REPO / "data" / case.csv
    common = [
        "--gamma",
        ",".join(str(g) for g in case.gammas),
        "--row_knn",
        str(case.row_knn),
        "--col_knn",
        str(case.col_knn),
        "--tol",
        str(case.tol),
        "--max_iter",
        str(case.max_iter),
        "--nthreads",
        str(case.nthreads),
        "--data",
        str(csv),
        "--verbose",
        "0",
    ]
    env = dict(os.environ, TMPDIR=str(workdir))  # cvxclustr.py leaves its temp files behind
    legacy_json, new_json = workdir / "legacy.json", workdir / "new.json"
    start = time.perf_counter()
    script = legacy_dir / ("exact" if exact else "src") / "cvxclustr.py"
    subprocess.run(
        [sys.executable, str(script), *common, "--output", str(legacy_json)], check=True, env=env, capture_output=True
    )
    legacy_time = time.perf_counter() - start
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-m", "cvxbiclustr", *common, "--output", str(new_json)],
        check=True,
        env=env,
        capture_output=True,
    )
    new_time = time.perf_counter() - start

    ref, new = json.loads(legacy_json.read_text()), json.loads(new_json.read_text())
    if sorted(ref) != sorted(new):
        report.fail(f"{case.name}: JSON keys differ: {sorted(set(ref) ^ set(new))}")
        return
    trees_equal = ref["rowJSON"] == new["rowJSON"] and ref["colJSON"] == new["colJSON"]
    names_equal = ref["rowName"] == new["rowName"] and ref["colName"] == new["colName"]
    data_equal = np.array_equal(np.array(ref["matrix0"]), np.array(new["matrix0"]))
    scale = float(np.abs(np.array(ref["matrix0"])).max())
    worst = 0.0
    for key in ref:
        if key.startswith("matrix") and key != "matrix0":
            worst = max(worst, float(np.max(np.abs(np.array(ref[key]) - np.array(new[key])))))
    report.add(
        case=case.name,
        check="pipeline",
        trees_equal=trees_equal,
        names_equal=names_equal,
        data_equal=data_equal,
        max_rel_heatmap_diff=worst / scale,
        legacy_s=round(legacy_time, 2),
        new_s=round(new_time, 2),
    )
    if not (names_equal and data_equal):
        report.fail(f"{case.name}: pipeline inputs differ (names={names_equal}, data={data_equal})")
    elif exact and not (trees_equal and worst == 0.0):
        report.fail(f"{case.name}: pipeline outputs differ (trees={trees_equal}, max diff={worst:.3g})")


# ------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy", required=True, type=Path, help="output directory of build_legacy.sh")
    parser.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    parser.add_argument("--checks", default="weights,solver,pipeline", help="checks to run")
    parser.add_argument("--json", type=Path, help="write the report to this file")
    args = parser.parse_args()

    info = cb.build_info()
    exact = bool(info["legacy_rng"])
    print(f"cvxbiclustr {cb.__version__} from {Path(cb.__file__).parent}")
    print(f"build: {info}  ->  {'bitwise' if exact else 'tolerance'} comparison\n")

    legacy, _ = import_legacy(args.legacy / "src")
    wanted = set(filter(None, args.cases.split(",")))
    checks = set(args.checks.split(","))
    report = Report()
    for case in CASES:
        if wanted and case.name not in wanted:
            continue
        print(f"== {case.name}")
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            if "weights" in checks and "weights" in case.checks:
                check_weights(legacy, case, report)
            if "solver" in checks and "solver" in case.checks:
                check_solver(args.legacy, legacy, case, report, exact, workdir)
            if "pipeline" in checks and "pipeline" in case.checks:
                check_pipeline(args.legacy, case, report, exact, workdir)
        for row in report.rows:
            if row["case"] == case.name and not row.get("_printed"):
                row["_printed"] = True
                print("  " + ", ".join(f"{k}={v}" for k, v in row.items() if not k.startswith("_")))

    for row in report.rows:
        row.pop("_printed", None)
    if args.json:
        payload = {"build": info, "exact": exact, "rows": report.rows, "failures": report.failures}
        args.json.write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n{len(report.failures)} failure(s)")
    for failure in report.failures:
        print(f"  - {failure}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
