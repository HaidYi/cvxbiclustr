import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cvxbiclustr import plotting  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_clustermap(president_path):
    cm = plotting.clustermap(president_path, level=4)
    n_rows, n_cols = president_path.shape
    assert sorted(cm.row_order.tolist()) == list(range(n_rows))
    assert sorted(cm.col_order.tolist()) == list(range(n_cols))
    # Clusters of the shown level are contiguous in the displayed order.
    labels = president_path[4].row_labels[cm.row_order]
    assert np.count_nonzero(np.diff(labels)) == president_path[4].n_row_clusters - 1
    cm = plotting.clustermap(president_path, level=-1, matrix="data", row_labels=False, height="gamma")
    assert cm.ax_heatmap.get_yticks().size == 0


def test_diverging_scale_is_centered(checkerboard):
    import cvxbiclustr as cb

    X, _, _ = checkerboard
    cm = plotting.clustermap(cb.bicluster(X, [1, 10]), level=0)
    image = cm.ax_heatmap.images[0]
    assert image.norm.vmin == pytest.approx(-image.norm.vmax)
    assert image.cmap.name == "cvxbiclustr_diverging"


def test_dendrogram_and_others(president_path, tmp_path):
    ax = plotting.dendrogram(president_path, "col", level=3)
    assert ax.get_title(loc="left") == "Column tree"
    plotting.dendrogram(president_path, "row", orientation="left", height="gamma")
    fig = plotting.path_heatmaps(president_path, levels=[0, 4, -1], ncols=2)
    assert len([ax for ax in fig.axes if ax.images]) == 4
    anim = plotting.animate_path(president_path, interval=200)
    anim.save(tmp_path / "path.gif", writer="pillow")
    assert (tmp_path / "path.gif").stat().st_size > 0
    ax = plotting.cluster_counts(president_path)
    assert len(ax.lines) == 2
    with pytest.raises(ValueError):
        plotting.dendrogram(president_path, "diagonal")
