# cvxbiclustr tutorial

This tutorial walks through convex biclustering with `cvxbiclustr` on the example data
shipped with the package. Installation is covered in the [README](../README.md#installation).
The figures are produced by [`make_figures.py`](make_figures.py).

1. [The model in one paragraph](#1-the-model-in-one-paragraph)
2. [A first solution path](#2-a-first-solution-path)
3. [Reading a level: labels and the biclustered matrix](#3-reading-a-level)
4. [Visualization](#4-visualization)
5. [Hierarchical trees](#5-hierarchical-trees)
6. [Fusion weights](#6-fusion-weights)
7. [Solver settings, threads and reproducibility](#7-solver-settings-threads-and-reproducibility)
8. [scikit-learn style estimator](#8-scikit-learn-style-estimator)
9. [Command line and JSON export](#9-command-line-and-json-export)
10. [Migrating from cvxclustr 0.3](#10-migrating-from-cvxclustr-03)

## 1. The model in one paragraph

For a data matrix `X` (n_rows × n_cols), convex biclustering [Chi et al., 2017] solves

```
minimize_U  ½‖X − U‖²_F  +  γ · ( Σ_(i,j) Wr_ij ‖U[i,:] − U[j,:]‖₂  +  Σ_(k,l) Wc_kl ‖U[:,k] − U[:,l]‖₂ )
```

The penalty pulls rows (and columns) of `U` together; with increasing `γ` more of them
become exactly equal ("fuse") and form clusters, and the matrix `U` becomes a checkerboard
of constant blocks — the biclusters. Solving for an increasing sequence of `γ` gives a
**solution path** whose nested clusterings define row and column trees. COBRAC [Yi et al.,
2021] makes the path fast by **compression**: once rows (columns) have fused, they are
merged into one weighted row (column), so later values of `γ` are solved on a much smaller
problem. Each problem is solved through its dual with FASTA, an accelerated proximal
gradient method.

## 2. A first solution path

```python
import cvxbiclustr as cb

X = cb.datasets.load_dataset("president")    # word usage of 44 U.S. presidents (75 stemmed words)
X.shape                                       # (44, 75)

path = cb.bicluster(X, gammas=[3, 5, 10, 20, 50, 100, 150, 200, 500, 1000], row_knn=4, col_knn=2)
print(path)
```

```
BiclusterPath(shape=(44, 75), n_levels=10)
       gamma  row clusters  col clusters   iters   time [s]
           3            25            47      64     0.0174
           5            22            36      85     0.0069
          10            16            20     113     0.0058
          20            12            15     156     0.0031
          50             6             5     228     0.0022
         100             5             5     168     0.0003
         150             4             3     258     0.0004
         200             4             3      31     0.0000
         500             2             3      95     0.0001
        1000             1             1      14     0.0000
```

`X` can be a NumPy array or a pandas DataFrame (whose index and columns become the row and
column names). The gammas are sorted increasingly; the path is a read-only sequence of
`PathLevel` objects, one per gamma. Note how the time per level drops as the problem is
compressed. `path.to_frame()` returns the same summary as a DataFrame.

## 3. Reading a level

```python
level = path[path.find(50)]          # or path[4]
level                                # PathLevel(gamma=50, row_clusters=6, col_clusters=5, n_iter=228)

level.row_labels                     # cluster of every row (president), shape (44,)
level.col_labels                     # cluster of every column (word), shape (75,)
level.U                              # biclustered estimate, shape (44, 75)
```

Which presidents are clustered together at γ = 50?

```python
import pandas as pd
pd.Series(path.row_names).groupby(level.row_labels).apply(list)
```

```
0  ['Abraham Lincoln', 'Andrew Jackson', 'Andrew Johnson', 'Benjamin Harrison', ...]   (19th century)
1  ['Barack Obama', 'Dwight D. Eisenhower', 'Franklin D. Roosevelt', 'George Bush', ...] (modern)
2  ['Calvin Coolidge', 'Herbert Hoover', 'Theodore Roosevelt', 'Woodrow Wilson']
3  ['Donald J. Trump']
4  ['George Washington', 'James A. Garfield', 'James Madison', 'John Adams', ...]     (founders)
5  ['Warren G. Harding']
```

Other useful attributes:

| attribute | meaning |
|---|---|
| `level.gamma` | the penalty parameter |
| `level.n_row_clusters`, `level.n_col_clusters` | number of clusters |
| `level.U_compressed` | the (small) solution of the compressed problem solved at this level; its rows/columns are the clusters of the previous level |
| `level.row_index`, `level.col_index` | row/column of `U_compressed` representing each original row/column (`U == U_compressed[np.ix_(row_index, col_index)]`) |
| `level.row_membership`, `level.col_membership` | how the rows/columns of `U_compressed` fuse at this level |
| `level.n_iter`, `level.step_size`, `level.objective`, `level.time` | solver diagnostics |
| `path.row_labels`, `path.col_labels` | labels of all levels, shape (n_levels, n_rows / n_cols) |

The clusterings are nested: two rows in the same cluster at one level stay together at all
larger gammas.

## 4. Visualization

All plotting functions live in `cvxbiclustr.plotting` (requires matplotlib). Rows and columns
are ordered by the trees of the path, so every cluster, at every level, is a contiguous block.

**Heatmap with dendrograms.** The dashed lines mark where the trees are cut for the level
shown; the white gaps separate its biclusters.

```python
from cvxbiclustr import plotting

cm = plotting.clustermap(path, level=path.find(50), col_labels=False)
cm.savefig("president.png", dpi=150, bbox_inches="tight")
```

![clustermap of the president data](images/president_clustermap.png)

Data with values of both signs get a diverging color map centered at 0 (lung cancer gene
expression, 100 genes × 56 tissue samples):

```python
lung = cb.datasets.load_dataset("lung100")
lung_path = cb.bicluster(lung, [1, 10, 100, 1000], row_knn=3, col_knn=5, tol=1e-4, max_iter=10000)
plotting.clustermap(lung_path, level=2, row_labels=False)
```

![clustermap of the lung data](images/lung100_clustermap.png)

`clustermap(..., matrix="data")` shows the original data in the same order, which is useful
to judge the fit; `cmap`, `center`, `vmin`, `vmax` override the color mapping.

**The path as small multiples** (shared order and color scale):

```python
plotting.path_heatmaps(path, levels=[0, 2, 4, 6, 8], ncols=3)
```

![heatmaps along the path](images/president_path.png)

**Animation** (as on the COBRAC web server):

```python
anim = plotting.animate_path(path, interval=900)
anim.save("president_path.gif", writer="pillow")
# in Jupyter: from IPython.display import HTML; HTML(anim.to_jshtml())
```

![animation of the path](images/president_path.gif)

**Number of clusters along the path:**

```python
plotting.cluster_counts(path)
```

![cluster counts](images/president_cluster_counts.png)

## 5. Hierarchical trees

The nested clusterings of the path define a row tree and a column tree.

```python
plotting.dendrogram(path, "row", level=path.find(50))   # height="rank" (default) or "gamma"
```

![row tree](images/president_row_tree.png)

The trees are standard SciPy linkage matrices, so the whole `scipy.cluster.hierarchy`
toolbox applies:

```python
from scipy.cluster.hierarchy import dendrogram, fcluster

Z_rows = path.row_linkage()                   # merges at level k get height k + 1
Z_cols = path.col_linkage(height="gamma")     # ... or height gamma_k
fcluster(Z_rows, t=4, criterion="maxclust")   # cut into (at most) 4 clusters
dendrogram(Z_rows, labels=path.row_names)
```

Rows merged at the same level are joined at the same height. If some clusters are still
separate at the largest gamma, they are joined at an artificial root above the last level
(labelled `root` on the axis).

For the D3 visualization of the web server, `path.row_tree()` and `path.col_tree()` return
the trees as nested `{"name": ..., "children": [...]}` dictionaries.

## 6. Fusion weights

The weights decide which pairs of rows/columns are pulled together. The default, as in
COBRAC, is a Gaussian kernel `exp(-phi · ‖x_i − x_j‖²)` restricted to the `k` nearest
neighbours and symmetrized:

```python
path = cb.bicluster(X, gammas, row_knn=4, col_knn=2, phi=0.01)        # the defaults

Wr = cb.gaussian_knn_weights(X.to_numpy(), k=4, phi=0.01)             # 44 x 44 sparse matrix
Wc = cb.gaussian_knn_weights(X.to_numpy().T, k=2, phi=0.01)           # 75 x 75
path = cb.bicluster(X, gammas, row_weights=Wr, col_weights=Wc)        # same result
```

Any non-negative `(n, n)` NumPy array or SciPy sparse matrix can be passed. Every stored
off-diagonal entry `W[i, j]` adds `γ·W[i,j]·‖u_i − u_j‖` to the penalty, so a symmetric
matrix counts each pair twice (the convention of cvxclustr 0.3, which keeps the gamma
values comparable with the paper and the web server).

* Sparse weights (small `k`) are much faster and usually give better clusters than dense ones.
* Rows in different connected components of the weight graph can never be fused, whatever γ.
* `row_weights=None` disables fusion of rows: the result is plain convex clustering of the
  columns (and vice versa).

## 7. Solver settings, threads and reproducibility

```python
cb.bicluster(X, gammas,
             solver="fasta",        # or "pgd" (projected gradient; set step_size)
             tol=1e-4,              # convergence tolerance (default 1e-3)
             max_iter=10000,        # per gamma (default 1000)
             seed=111,              # seed of FASTA's random step-size probe
             n_threads=4,           # OpenMP threads (None = all cores)
             verbose=True,          # one progress line per gamma
             solver_options={"window": 10, "stepsize_shrink": 0.2})   # see cvxbiclustr.FastaOptions
```

* **Threads** only change the speed: results are identical for any `n_threads`. Most of the
  gain comes on large problems (thousands of rows/columns).
* **Determinism**: for fixed data and settings, results are bitwise reproducible, and the
  same on every platform up to the rounding of the BLAS library. If you link a pthreads
  build of OpenBLAS, set `OPENBLAS_NUM_THREADS=1` for results that are independent of the
  machine's core count (the conda instructions in the README use the OpenMP build, for which
  this is automatic).
* **Tolerance and stability**: the solutions are approximate, and the fusion test, which is
  unchanged from COBRAC, uses the solver's final step size. With the default `tol=1e-3`,
  clusterings at intermediate gammas can depend slightly on the solver's starting point.
  For example, on the president data, changing `seed` changes the number of row clusters at
  γ = 10–20 by one or two. Check important results by re-running with another `seed` and a
  smaller `tol` (e.g. `1e-4` or `1e-5`), and prefer clusters that are stable.
* Interrupting a long computation with Ctrl-C works (also in Jupyter).

## 8. scikit-learn style estimator

```python
model = cb.ConvexBiclustering(gammas=[10, 100, 1000], row_knn=4, col_knn=2).fit(X)
model.row_labels_, model.column_labels_     # labels at the largest gamma
model.path_                                  # the full BiclusterPath
model.get_params(); model.set_params(tol=1e-4)
```

## 9. Command line and JSON export

The `cvxbiclustr` command replaces the `cvxclustr.py` script of version 0.3 (same options,
same output):

```bash
cvxbiclustr --data data/lung100.csv --gamma 1,10,100,1000 --row_knn 3 --col_knn 5 \
            --tol 0.0001 --max_iter 10000 --nthreads 4 --output lung100.json
```

* `--data`: CSV with a header row and the row names in the first column.
* `--rgfile` / `--cgfile`: custom weight matrices in Matrix Market format (if only one is
  given, the other dimension is not fused).
* New options: `--solver {fasta,pgd}`, `--lr` (PGD step size), `--phi`, `--seed`.

From Python, `path.to_json("result.json")` writes the same file and `path.to_dict()` returns
it as a dictionary: `rowJSON`/`colJSON` (trees), `rowName`/`colName`, `matrix0` (the data)
and `matrix<gamma>` (the biclustered matrix `U` at every gamma).

## 10. Migrating from cvxclustr 0.3

| 0.3 | 0.4 |
|---|---|
| `autoreconf -i && ./configure && make && make install`, then `make` | `pip install .` |
| `python cvxclustr.py --data ... --gamma ...` | `cvxbiclustr --data ... --gamma ...` (same options) |
| `cvxclustr_path` binary, `.mtx` temporary files | `cvxbiclustr.bicluster(X, gammas)` in-process |
| `postprocessing.create_tree` | `path.row_tree()`, `path.col_tree()`, `path.to_dict()` |
| `kernel_weight` + `knn_weight` | `cvxbiclustr.gaussian_knn_weights` (identical weights) |
| igraph dependency | none |

The regression check in [`tools/legacy_check`](../tools/legacy_check/README.md) shows that
the new package reproduces 0.3 bit for bit when built in its compatibility configuration.
The default build gives the same clusterings up to the tolerance effects described in
[section 7](#7-solver-settings-threads-and-reproducibility).
