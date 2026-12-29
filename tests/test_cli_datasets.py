import json

import numpy as np
import pytest
from scipy.io import mmwrite

import cvxbiclustr as cb
from cvxbiclustr.cli import main


def test_datasets():
    assert cb.datasets.available_datasets() == ["lung100", "lung500", "president"]
    frame = cb.datasets.load_dataset("lung100")
    assert frame.shape == (100, 56)
    data = cb.datasets.load_dataset("lung100", as_frame=False)
    np.testing.assert_array_equal(data.data, frame.to_numpy())
    assert data.row_names == list(frame.index)
    with pytest.raises(ValueError):
        cb.datasets.load_dataset("nope")


def test_cli_matches_api(tmp_path):
    out = tmp_path / "out.json"
    csv = cb.datasets.dataset_path("president")
    assert main(["--data", str(csv), "--gamma", "10,3,50", "--output", str(out), "--verbose", "0"]) == 0
    result = json.loads(out.read_text())
    path = cb.bicluster(cb.datasets.load_dataset("president"), [3, 10, 50])
    assert result == json.loads(path.to_json())


def test_cli_with_graph_files(tmp_path):
    frame = cb.datasets.load_dataset("president")
    Wc = cb.gaussian_knn_weights(frame.to_numpy().T, 2)
    mmwrite(str(tmp_path / "cols.mtx"), Wc)
    out = tmp_path / "out.json"
    main(
        [
            "--data",
            str(cb.datasets.dataset_path("president")),
            "--gamma",
            "10,100",
            "--cgfile",
            str(tmp_path / "cols.mtx"),
            "--output",
            str(out),
            "--verbose",
            "0",
        ]
    )
    result = json.loads(out.read_text())
    # Only a column graph: rows are never fused (one root child per row).
    assert len(result["rowJSON"]["children"]) == frame.shape[0]


def test_cli_rejects_bad_gamma(capsys):
    with pytest.raises(SystemExit):
        main(["--data", "x.csv", "--gamma", "a,b", "--output", "o.json"])
