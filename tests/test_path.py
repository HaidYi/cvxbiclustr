"""Tests of BiclusterPath post-processing: trees, linkage matrices and the legacy JSON."""

import json

import numpy as np
import pytest
from legacy_postprocessing import create_tree
from scipy.cluster import hierarchy


def _legacy_data(path):
    return {
        float(f"{lvl.gamma:g}"): {
            "row_memship": lvl.row_membership.tolist(),
            "col_memship": lvl.col_membership.tolist(),
            "heatmap": np.array(lvl.U_compressed),
        }
        for lvl in path
    }


def test_trees_and_heatmaps_match_legacy_postprocessing(president_path):
    row_tree, data = create_tree("row_memship", _legacy_data(president_path))
    col_tree, data = create_tree("col_memship", data)
    assert president_path.row_tree() == row_tree
    assert president_path.col_tree() == col_tree
    for lvl in president_path:
        np.testing.assert_array_equal(data[float(f"{lvl.gamma:g}")]["heatmap"], lvl.U)


def test_legacy_json(president_path, president, tmp_path):
    out = tmp_path / "result.json"
    president_path.to_json(out)
    result = json.loads(out.read_text())
    expected_keys = {"rowJSON", "colJSON", "rowName", "colName", "matrix0"} | {
        f"matrix{float(g)}" for g in president_path.gammas
    }
    assert set(result) == expected_keys
    assert result["rowName"] == list(president.index)
    np.testing.assert_array_equal(result["matrix0"], president.to_numpy())
    np.testing.assert_array_equal(result["matrix50.0"], president_path[president_path.find(50)].U)
    assert json.loads(president_path.to_json()) == result


@pytest.mark.parametrize("height", ["rank", "gamma"])
def test_linkage_matrices(president_path, height):
    for Z, n, memberships in (
        (president_path.row_linkage(height), president_path.shape[0], president_path.row_labels),
        (president_path.col_linkage(height), president_path.shape[1], president_path.col_labels),
    ):
        assert Z.shape == (n - 1, 4)
        assert hierarchy.is_valid_linkage(Z) and hierarchy.is_monotonic(Z)
        assert Z[-1, 3] == n
        # Cutting the tree between the levels reproduces every level's clustering.
        heights = np.arange(1, len(president_path) + 1) if height == "rank" else president_path.gammas
        for k, labels in enumerate(memberships):
            # Above the last level only the root is left, if the path ended before merging everything.
            upper = heights[k + 1] if k + 1 < len(heights) else max(heights[k], Z[-1, 2])
            cut = hierarchy.fcluster(Z, t=0.5 * (heights[k] + upper), criterion="distance")
            assert len(np.unique(cut)) == len(np.unique(labels))
            assert np.all([len(np.unique(cut[labels == c])) == 1 for c in np.unique(labels)])


def test_unfinished_path_gets_a_root(checkerboard):
    import cvxbiclustr as cb

    X, _, _ = checkerboard
    path = cb.bicluster(X, [0.1])  # far from a single cluster
    Z = path.row_linkage()
    assert hierarchy.is_valid_linkage(Z) and Z[-1, 2] == 2.0  # root above level 1


def test_find_and_sequence(president_path):
    assert president_path.find(100) == 5
    with pytest.raises(KeyError):
        president_path.find(7)
    assert len(president_path[2:4]) == 2
    assert "BiclusterPath" in repr(president_path)
    frame = president_path.to_frame()
    assert list(frame.columns) == ["gamma", "n_row_clusters", "n_col_clusters", "n_iter", "time"]
