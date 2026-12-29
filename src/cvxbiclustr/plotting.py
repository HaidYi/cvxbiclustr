"""Plots of convex biclustering results (requires matplotlib).

=====================  =================================================================
:func:`clustermap`     heatmap of the biclustered matrix with row and column dendrograms
:func:`dendrogram`     the row or column tree of a solution path
:func:`path_heatmaps`  small multiples of the heatmap along the path
:func:`animate_path`   animation of the heatmap along the path (save as GIF / MP4)
:func:`cluster_counts` number of row and column clusters versus gamma
=====================  =================================================================

Rows and columns are ordered by the leaves of the trees implied by the solution path, so
every cluster -- at every level -- occupies a contiguous block of the heatmap.

Colors: magnitudes use a single-hue (blue) sequential ramp; data with both signs use a
blue/red diverging map with a neutral gray midpoint at ``center`` (default 0). Both are
lightness-matched so the encoding survives grayscale printing and color-vision deficiency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
except ImportError as err:  # pragma: no cover
    raise ImportError("cvxbiclustr.plotting requires matplotlib: pip install 'cvxbiclustr[plot]'") from err

from scipy.cluster import hierarchy

from .path import BiclusterPath, PathLevel

__all__ = [
    "clustermap",
    "dendrogram",
    "path_heatmaps",
    "animate_path",
    "cluster_counts",
    "sequential_cmap",
    "diverging_cmap",
    "ClusterMap",
]

# Ink and chart chrome.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
# First two categorical slots (validated pair).
SERIES = ("#2a78d6", "#eb6834")

# Sequential: one hue (blue), light -> dark.
_SEQUENTIAL = [
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
]
# Diverging: blue <-> neutral gray <-> red; the red arm matches the blue arm's OKLab
# lightness step for step (0.34 ... 0.91), so both arms are monotone and symmetric.
_DIVERGING = [
    "#0d366b",
    "#184f95",
    "#256abf",
    "#3987e5",
    "#6da7ec",
    "#9ec5f4",
    "#cde2fb",
    "#f0efec",
    "#fed4d0",
    "#f7aba4",
    "#ed7f78",
    "#e14c4a",
    "#ba3334",
    "#902123",
    "#671215",
]

_AUTO_LABEL_LIMIT = 60  # show row/column names automatically up to this many


def sequential_cmap() -> mcolors.Colormap:
    """Single-hue (blue) sequential colormap used for magnitudes."""
    return mcolors.LinearSegmentedColormap.from_list("cvxbiclustr_sequential", _SEQUENTIAL)


def diverging_cmap() -> mcolors.Colormap:
    """Blue / gray / red diverging colormap used for data with both signs."""
    return mcolors.LinearSegmentedColormap.from_list("cvxbiclustr_diverging", _DIVERGING)


@dataclass
class ClusterMap:
    """Figure and axes created by :func:`clustermap`."""

    figure: Any
    ax_heatmap: Any
    ax_row_dendrogram: Any
    ax_col_dendrogram: Any
    ax_colorbar: Any
    row_order: np.ndarray
    col_order: np.ndarray

    def savefig(self, *args: Any, **kwargs: Any) -> None:
        self.figure.savefig(*args, **kwargs)


# ---------------------------------------------------------------------- helpers
def _level(path: BiclusterPath, level: Union[int, PathLevel]) -> Tuple[int, PathLevel]:
    if isinstance(level, PathLevel):
        return path.levels.index(level), level
    index = range(len(path))[level]  # supports negative indices, raises IndexError
    return index, path[index]


def _color_scale(values: Sequence[np.ndarray], cmap, center, vmin, vmax):
    lo = min(float(np.min(v)) for v in values)
    hi = max(float(np.max(v)) for v in values)
    if center is None and cmap is None and lo < 0 < hi:
        center = 0.0
    if center is not None:
        half = max(abs(lo - center), abs(hi - center)) or 1.0
        vmin = center - half if vmin is None else vmin
        vmax = center + half if vmax is None else vmax
        cmap = diverging_cmap() if cmap is None else cmap
    else:
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
        cmap = sequential_cmap() if cmap is None else cmap
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    return cmap, mcolors.Normalize(vmin=vmin, vmax=vmax)


def _leaf_order(Z: np.ndarray, n: int) -> np.ndarray:
    if n == 1:
        return np.zeros(1, dtype=np.int64)
    return np.asarray(hierarchy.dendrogram(Z, no_plot=True)["leaves"], dtype=np.int64)


def _cut_height(path: BiclusterPath, index: int, height: str) -> float:
    """Height between the merges of level `index` and those of the next level."""
    levels, root = path._heights(height)
    upper = levels[index + 1] if index + 1 < len(levels) else root
    return 0.5 * (float(levels[index]) + float(upper))


def _draw_tree(ax, Z: np.ndarray, n: int, orientation: str, labels=None, leaf_font_size=None) -> None:
    if n == 1:
        ax.set_axis_off()
        return
    hierarchy.dendrogram(
        Z,
        ax=ax,
        orientation=orientation,
        labels=labels,
        no_labels=labels is None,
        leaf_font_size=leaf_font_size,
        link_color_func=lambda _k: INK_SECONDARY,
    )
    for collection in ax.collections:
        collection.set_linewidth(0.9)


def _strip(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _boundaries(labels_in_order: np.ndarray) -> np.ndarray:
    """Positions (in cell units) where the cluster label changes."""
    return np.flatnonzero(np.diff(labels_in_order) != 0) + 1


def _resolve_names(spec, names: Optional[List[Any]], n: int) -> Optional[List[str]]:
    if spec is False:
        return None
    if spec is None:
        if n > _AUTO_LABEL_LIMIT:
            return None
        spec = True
    if spec is True:
        return [str(x) for x in (names if names is not None else range(n))]
    spec = [str(x) for x in spec]
    if len(spec) != n:
        raise ValueError(f"expected {n} labels, got {len(spec)}")
    return spec


def _gamma_tick_labels(path: BiclusterPath, height: str, has_root: bool):
    levels, root = path._heights(height)
    ticks = [float(h) for h in levels]
    labels = [f"{g:g}" for g in path.gammas]
    if has_root:  # clusters still separate at the largest gamma are joined at a root
        ticks.append(root)
        labels.append("root")
    return ticks, labels


# -------------------------------------------------------------------- clustermap
def clustermap(
    path: BiclusterPath,
    level: Union[int, PathLevel] = -1,
    *,
    matrix: str = "estimate",
    cmap=None,
    center: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    height: str = "rank",
    row_labels=None,
    col_labels=None,
    cluster_gaps: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
) -> ClusterMap:
    """Heatmap of a level of the path with row and column dendrograms.

    Parameters
    ----------
    path : BiclusterPath
    level : int or PathLevel, default -1
        Level to show (index into the path).
    matrix : {"estimate", "data"}, default "estimate"
        Show the biclustered estimate ``U`` of the level, or the original data in the
        same order (useful to judge the fit).
    cmap, center, vmin, vmax :
        Color mapping. By default a diverging map centered at 0 is used when the values
        have both signs, a sequential one otherwise.
    height : {"rank", "gamma"}, default "rank"
        Dendrogram heights: level number or gamma value of each merge.
    row_labels, col_labels : bool or sequence, optional
        Tick labels; by default the names are shown when there are at most 60.
    cluster_gaps : bool, default True
        Separate the biclusters of the level by thin gaps.
    figsize : (width, height), optional
    title : str, optional
        Figure title; defaults to the gamma and the number of biclusters.

    Returns
    -------
    ClusterMap
    """
    index, lvl = _level(path, level)
    if matrix not in ("estimate", "data"):
        raise ValueError(f"matrix must be 'estimate' or 'data', got {matrix!r}")
    values = lvl.U if matrix == "estimate" else path.data
    n_rows, n_cols = values.shape

    Z_rows, Z_cols = path.row_linkage(height), path.col_linkage(height)
    row_order, col_order = _leaf_order(Z_rows, n_rows), _leaf_order(Z_cols, n_cols)
    shown = values[np.ix_(row_order, col_order)]
    cmap, norm = _color_scale([values], cmap, center, vmin, vmax)

    rnames = _resolve_names(row_labels, path.row_names, n_rows)
    cnames = _resolve_names(col_labels, path.col_names, n_cols)
    if figsize is None:
        width = float(np.clip(3.5 + 0.14 * n_cols + (1.2 if rnames else 0.0), 6.0, 15.0))
        tall = float(np.clip(2.8 + 0.14 * n_rows + (1.0 if cnames else 0.0), 5.0, 15.0))
        figsize = (width, tall)

    fig = plt.figure(figsize=figsize, facecolor=SURFACE)
    top = 1.0 - 0.45 / figsize[1]  # leave ~0.45 inch for the title
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.18, 1.0],
        height_ratios=[0.18, 1.0],
        wspace=0.01,
        hspace=0.01,
        left=0.02,
        right=0.98 if not rnames else 0.86,
        top=top,
        bottom=0.04 if not cnames else 0.12,
    )
    ax_heat = fig.add_subplot(grid[1, 1])
    ax_rows = fig.add_subplot(grid[1, 0], sharey=ax_heat)
    ax_cols = fig.add_subplot(grid[0, 1], sharex=ax_heat)
    corner = grid[0, 0].subgridspec(3, 1, height_ratios=[1.0, 0.22, 1.2])
    ax_cbar = fig.add_subplot(corner[1])

    # Heatmap in dendrogram coordinates (scipy places leaf k at 10 k + 5).
    image = ax_heat.imshow(
        shown,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(0, 10 * n_cols, 0, 10 * n_rows),
    )
    if cluster_gaps:
        for pos in _boundaries(lvl.row_labels[row_order]):
            ax_heat.axhline(10 * pos, color=SURFACE, linewidth=1.4)
        for pos in _boundaries(lvl.col_labels[col_order]):
            ax_heat.axvline(10 * pos, color=SURFACE, linewidth=1.4)

    _draw_tree(ax_rows, Z_rows, n_rows, "left")
    _draw_tree(ax_cols, Z_cols, n_cols, "top")
    cut = _cut_height(path, index, height)
    if n_rows > 1:
        ax_rows.axvline(cut, color=INK_MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
    if n_cols > 1:
        ax_cols.axhline(cut, color=INK_MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
    for ax in (ax_rows, ax_cols):
        _strip(ax)
        ax.set_facecolor(SURFACE)

    ax_heat.set_xlim(0, 10 * n_cols)
    ax_heat.set_ylim(10 * n_rows, 0)  # first leaf on top
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    font = 7 if max(n_rows, n_cols) > 30 else 8
    if rnames:
        ax_heat.yaxis.tick_right()
        ax_heat.set_yticks(
            10 * np.arange(n_rows) + 5, [rnames[i] for i in row_order], fontsize=font, color=INK_SECONDARY
        )
    else:
        ax_heat.set_yticks([])
    if cnames:
        ax_heat.set_xticks(
            10 * np.arange(n_cols) + 5, [cnames[j] for j in col_order], fontsize=font, color=INK_SECONDARY, rotation=90
        )
    else:
        ax_heat.set_xticks([])
    ax_heat.tick_params(length=0, pad=2)
    ax_rows.tick_params(labelleft=False, left=False)
    ax_cols.tick_params(labelbottom=False, bottom=False)

    cbar = fig.colorbar(image, cax=ax_cbar, orientation="horizontal")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=2)
    cbar.ax.set_title("estimate" if matrix == "estimate" else "data", fontsize=8, color=INK_SECONDARY, pad=3)

    if title is None:
        title = (
            f"γ = {lvl.gamma:g}  ·  {lvl.n_row_clusters} row × {lvl.n_col_clusters} column clusters"
            if matrix == "estimate"
            else f"data, ordered by the path  ·  γ = {lvl.gamma:g} clusters marked"
        )
    fig.suptitle(title, fontsize=11, color=INK, x=0.02, y=1.0 - 0.12 / figsize[1], ha="left", va="top")
    return ClusterMap(fig, ax_heat, ax_rows, ax_cols, ax_cbar, row_order, col_order)


# -------------------------------------------------------------------- dendrogram
def dendrogram(
    path: BiclusterPath,
    axis: str = "row",
    *,
    ax=None,
    height: str = "rank",
    labels=None,
    orientation: str = "top",
    level: Optional[Union[int, PathLevel]] = None,
    leaf_font_size: Optional[float] = None,
):
    """Draws the row (``axis="row"``) or column (``axis="col"``) tree of the path.

    Merges are drawn at the level number (``height="rank"``, axis labelled with the
    corresponding gamma) or at the gamma value (``height="gamma"``). Clusters that are
    still separate at the largest gamma are joined at an artificial ``root``. Pass
    ``level`` to mark the cut that yields the clusters of that level.

    Returns the matplotlib axes.
    """
    if axis not in ("row", "col"):
        raise ValueError(f"axis must be 'row' or 'col', got {axis!r}")
    if orientation not in ("top", "bottom", "left", "right"):
        raise ValueError(f"invalid orientation {orientation!r}")
    Z = path.row_linkage(height) if axis == "row" else path.col_linkage(height)
    n = path.shape[0] if axis == "row" else path.shape[1]
    names = _resolve_names(labels, path.row_names if axis == "row" else path.col_names, n)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6.0, min(16.0, 0.16 * n + 2)), 3.6), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
    _draw_tree(ax, Z, n, orientation, labels=names, leaf_font_size=leaf_font_size or 7)

    vertical = orientation in ("top", "bottom")
    last = path[-1]
    has_root = (last.n_row_clusters if axis == "row" else last.n_col_clusters) > 1
    ticks, tick_labels = _gamma_tick_labels(path, height, has_root)
    if height == "rank":
        (ax.set_yticks if vertical else ax.set_xticks)(ticks, tick_labels)
    (ax.set_ylabel if vertical else ax.set_xlabel)("γ" if height == "gamma" else "γ (merge level)", color=INK_SECONDARY)
    if level is not None:
        index, _ = _level(path, level)
        cut = _cut_height(path, index, height)
        (ax.axhline if vertical else ax.axvline)(cut, color=INK_MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
    for side, spine in ax.spines.items():
        spine.set_visible(side == ("left" if vertical else "bottom"))
        spine.set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=7)
    ax.set_title(f"{'Row' if axis == 'row' else 'Column'} tree", fontsize=10, color=INK, loc="left")
    return ax


# ------------------------------------------------------------ small multiples
def path_heatmaps(
    path: BiclusterPath,
    levels: Optional[Sequence[int]] = None,
    *,
    include_data: bool = True,
    ncols: int = 4,
    cmap=None,
    center: Optional[float] = None,
    panel_size: float = 2.6,
):
    """Small multiples of the heatmap along the path, with a shared order and color scale.

    Parameters
    ----------
    levels : sequence of int, optional
        Levels to show (default: all).
    include_data : bool, default True
        Start with a panel of the original data.
    ncols : int, default 4
        Panels per row.

    Returns the matplotlib figure.
    """
    indices = list(range(len(path))) if levels is None else [_level(path, k)[0] for k in levels]
    n_rows, n_cols = path.shape
    row_order = _leaf_order(path.row_linkage(), n_rows)
    col_order = _leaf_order(path.col_linkage(), n_cols)
    panels = ([("data", path.data, None)] if include_data else []) + [
        (f"γ = {path[k].gamma:g}", path[k].U, path[k]) for k in indices
    ]
    cmap, norm = _color_scale([p[1] for p in panels], cmap, center, None, None)

    ncols = max(1, min(ncols, len(panels)))
    nrows = -(-len(panels) // ncols)
    aspect = n_rows / n_cols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_size * ncols + 0.8, panel_size * aspect * nrows + 0.6 * nrows),
        squeeze=False,
        facecolor=SURFACE,
    )
    image = None
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (label, values, lvl) in zip(axes.flat, panels):
        image = ax.imshow(
            values[np.ix_(row_order, col_order)], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest"
        )
        ax.set_axis_on()
        _strip(ax)
        ax.set_title(label, fontsize=9, color=INK, loc="left", pad=12)
        caption = "input" if lvl is None else f"{lvl.n_row_clusters} × {lvl.n_col_clusters} clusters"
        ax.text(0.0, 1.01, caption, transform=ax.transAxes, fontsize=7, color=INK_SECONDARY, va="bottom")
    cbar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=2)
    return fig


def animate_path(
    path: BiclusterPath,
    *,
    include_data: bool = True,
    interval: int = 900,
    cmap=None,
    center: Optional[float] = None,
    figsize: Optional[Tuple[float, float]] = None,
    repeat: bool = True,
):
    """Animation of the biclustered heatmap along the path.

    Returns a :class:`matplotlib.animation.FuncAnimation`; save it with
    ``anim.save("path.gif", writer="pillow")`` or display it in Jupyter with
    ``IPython.display.HTML(anim.to_jshtml())``.
    """
    from matplotlib.animation import FuncAnimation

    n_rows, n_cols = path.shape
    row_order = _leaf_order(path.row_linkage(), n_rows)
    col_order = _leaf_order(path.col_linkage(), n_cols)
    frames = ([("data", path.data, None)] if include_data else []) + [
        (f"γ = {lvl.gamma:g}", lvl.U, lvl) for lvl in path
    ]
    cmap, norm = _color_scale([f[1] for f in frames], cmap, center, None, None)
    if figsize is None:
        figsize = (6.4, float(np.clip(6.4 * n_rows / n_cols, 3.0, 8.0)))
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    _strip(ax)
    image = ax.imshow(
        frames[0][1][np.ix_(row_order, col_order)], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest"
    )
    cbar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=2)
    title = ax.set_title("", fontsize=11, color=INK, loc="left")

    def update(k: int):
        label, values, lvl = frames[k]
        image.set_data(values[np.ix_(row_order, col_order)])
        suffix = "" if lvl is None else f"  ·  {lvl.n_row_clusters} × {lvl.n_col_clusters} clusters"
        title.set_text(label + suffix)
        return image, title

    update(0)
    return FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False, repeat=repeat)


# ---------------------------------------------------------------- cluster counts
def cluster_counts(path: BiclusterPath, *, ax=None, log_x: Optional[bool] = None):
    """Number of row and column clusters versus gamma.

    Returns the matplotlib axes.
    """
    gammas = path.gammas
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 3.4), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
    if log_x is None:
        log_x = bool(np.all(gammas > 0)) and gammas.max() / max(gammas.min(), 1e-300) > 20
    series = (("rows", path.n_row_clusters, SERIES[0]), ("columns", path.n_col_clusters, SERIES[1]))
    for label, counts, color in series:
        # The two lines usually converge (to one cluster each), so they are identified by the
        # legend rather than by end-of-line labels that would collide.
        ax.plot(
            gammas,
            counts,
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=label,
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("γ", color=INK_SECONDARY)
    ax.set_ylabel("clusters", color=INK_SECONDARY)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY, loc="upper right")
    ax.set_title("Clusters along the path", fontsize=10, color=INK, loc="left")
    return ax
