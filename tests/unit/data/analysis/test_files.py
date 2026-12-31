"""Tables, JSON, gradient tables and the other small files."""

import json

import numpy as np
import pytest
import torch

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.data.analysis import Gradients, Pulse, Streamlines, Table, files


def test_a_table_round_trips_with_missing_cells(tmp_path) -> None:
    path = tmp_path / "t.tsv"
    files.write_table(path, Table({"a": (1.5, float("nan"), 1e-12), "name": ("x", None, "y z")}))
    assert path.read_text() == "a\tname\n1.5\tx\nn/a\tn/a\n1e-12\ty z\n"
    table = files.load_table(path)
    assert table.columns["a"] == (1.5, None, 1e-12) and len(table) == 3
    with pytest.raises(ValueError, match="'a' holds a cell that is not a number"):
        table.numbers("a")


@pytest.mark.parametrize(
    "text,says",
    [("a\ta\n1\t2\n", "distinct"), ("", "header"), ("a\tb\n1\t2\n3\n", r"lines \[3\]")],
)
def test_a_bad_table(tmp_path, text, says) -> None:
    (tmp_path / "t.tsv").write_text(text)
    with pytest.raises(ValueError, match=says):
        files.load_table(tmp_path / "t.tsv")


def test_json_holds_tensors_and_no_nan(tmp_path) -> None:
    value = {1: torch.tensor([1.0, float("inf")]), "b": np.int64(3), "c": (np.float32(0.5),)}
    files.write_json(tmp_path / "a.json", value)  # ty: ignore[invalid-argument-type]
    assert json.loads((tmp_path / "a.json").read_text()) == {"1": [1.0, None], "b": 3, "c": [0.5]}
    (tmp_path / "b.json").write_text("[1]")
    with pytest.raises(ValueError, match="one JSON object"):
        files.load_json(tmp_path / "b.json")


def test_a_response_file_holds_coefficients_alone(tmp_path) -> None:
    path, spec = tmp_path / "r.json", AnalysisInput(kind="response", path="r")
    files.write_response(path, torch.tensor([3.0, -1.0]))
    assert files.read_response(spec, path, "cpu").tolist() == [3.0, -1.0]
    path.write_text('{"coefs": [1]}')
    with pytest.raises(ValueError, match="'coefficients' alone"):
        files.read_response(spec, path, "cpu")


def test_gradients_are_written_as_fsl_does(tmp_path) -> None:
    path = tmp_path / "g.bval"
    table = Gradients(np.array([0.0, 1000]), np.array([[0, 0, 0], [0.6, 0.8, 0]]))
    files.write_gradients(path, table)
    assert path.read_text() == "0 1000\n"
    spec = AnalysisInput(kind="gradients", path=str(path), bvec=str(tmp_path / "g.bvec"))
    np.testing.assert_allclose(files.read_gradients(spec, path, "cpu").bvecs, table.bvecs)
    path.write_text("0 1000 1000\n")
    with pytest.raises(ValueError, match="3 b-values but 2 directions"):
        files.read_gradients(spec, path, "cpu")


def test_a_transform_and_a_pulse(tmp_path) -> None:
    matrix = np.eye(4)
    matrix[:3, 3] = [1, -2, 3]
    files.write_transform(tmp_path / "m.tfm", matrix)
    spec = AnalysisInput(kind="transform", path="m")
    np.testing.assert_allclose(files.read_transform(spec, tmp_path / "m.tfm", "cpu"), matrix)
    files.write_pulse(tmp_path / "p.npz", Pulse(np.array([1 + 2j, 3]), 1e-5))
    with np.load(tmp_path / "p.npz") as saved:
        assert saved["rf_hz"].tolist() == [1 + 2j, 3] and saved["dt_s"] == 1e-5


def test_streamlines_are_cut_by_their_lengths(tmp_path) -> None:
    nib = pytest.importorskip("nibabel")
    from spectramr_io.spatial import Grid

    grid = Grid.from_affine(np.diag([2.0, 2, 2, 1]), (4, 4, 4))
    points = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 2, 2]], dtype=torch.float64)
    value = Streamlines(points, torch.tensor([2, 1]), grid)
    files.write_streamlines(tmp_path / "s.tck", value)
    lines = nib.streamlines.load(tmp_path / "s.tck").streamlines
    assert [len(line) for line in lines] == [2, 1]
    np.testing.assert_allclose(lines[0], [[0, 0, 0], [2, 0, 0]], atol=1e-6)
