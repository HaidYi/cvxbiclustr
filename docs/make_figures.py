"""Regenerates the figures of docs/tutorial.md:  python docs/make_figures.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cvxbiclustr as cb  # noqa: E402
from cvxbiclustr import plotting  # noqa: E402

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)
SAVE = dict(dpi=130, bbox_inches="tight")

# President speeches: 44 presidents x 75 words.
X = cb.datasets.load_dataset("president")
path = cb.bicluster(X, gammas=[3, 5, 10, 20, 50, 100, 150, 200, 500, 1000], row_knn=4, col_knn=2)

plotting.clustermap(path, level=path.find(50), col_labels=False).savefig(OUT / "president_clustermap.png", **SAVE)
plotting.path_heatmaps(path, levels=[0, 2, 4, 6, 8], ncols=3).savefig(OUT / "president_path.png", **SAVE)

fig, ax = plt.subplots(figsize=(11, 3.6))
plotting.dendrogram(path, "row", ax=ax, level=path.find(50))
fig.savefig(OUT / "president_row_tree.png", **SAVE)

fig, ax = plt.subplots(figsize=(6, 3.4))
plotting.cluster_counts(path, ax=ax)
fig.savefig(OUT / "president_cluster_counts.png", **SAVE)

# Lung cancer gene expression: 100 genes x 56 samples (values of both signs).
lung = cb.datasets.load_dataset("lung100")
lung_path = cb.bicluster(lung, gammas=[1, 10, 100, 1000], row_knn=3, col_knn=5, tol=1e-4, max_iter=10000)
plotting.clustermap(lung_path, level=2, row_labels=False).savefig(OUT / "lung100_clustermap.png", **SAVE)

anim = plotting.animate_path(path, interval=900)
anim.save(OUT / "president_path.gif", writer="pillow", dpi=80)
plt.close("all")
print(f"figures written to {OUT}")
