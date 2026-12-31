"""NIfTI in and out by declared layout."""

import numpy as np
import pytest
import torch

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.data.analysis import get_kind
from spectramr.data.plane.writers.service import WRITER

AFFINE = np.array([[0.0, -2, 0, 5], [1.5, 0, 0, -7], [0, 0, 3, 11], [0, 0, 0, 1]])


def _file(tmp_path, array, **kw):
    path = tmp_path / "x.nii.gz"
    WRITER.write_volume(path, np.asarray(array), AFFINE, units="mm", **kw)
    return path


def _read(kind: str, path, **extra):
    return get_kind(kind).read(AnalysisInput(kind=kind, path=str(path), **extra), path, "cpu")  # ty: ignore[not-callable]


@pytest.mark.parametrize(
    "kind,array,dtype",
    [
        ("volume", np.arange(24, dtype="int16").reshape(2, 3, 4), torch.float32),
        ("series", np.random.default_rng(0).random((2, 3, 4, 5)), torch.float32),
        ("labels", np.arange(24, dtype="float32").reshape(2, 3, 4), torch.int32),
        ("mask", (np.arange(24) % 2).astype("uint8").reshape(2, 3, 4), torch.bool),
        ("wave", (np.arange(24) * (1 - 2j)).astype("complex64").reshape(2, 3, 4), torch.complex64),
        ("displacement", np.random.default_rng(1).random((2, 3, 4, 3)), torch.float32),
    ],
)
def test_a_written_image_reads_back(tmp_path, kind, array, dtype) -> None:
    image = _read(kind, _file(tmp_path, array))
    assert image.data.dtype == dtype
    np.testing.assert_allclose(image.data.numpy(), array, rtol=1e-6)
    out = tmp_path / "deep" / "y.nii.gz"
    get_kind(kind).write(out, image)  # ty: ignore[not-callable]
    again = _read(kind, out)
    assert torch.equal(again.data, image.data)
    np.testing.assert_allclose(again.affine, AFFINE, atol=1e-5)


def test_labels_beyond_16_bits_survive(tmp_path) -> None:
    image = _read("labels", _file(tmp_path, np.full((2, 2, 2), 70000, "int32")))
    get_kind("labels").write(tmp_path / "y.nii.gz", image)  # ty: ignore[not-callable]
    assert int(_read("labels", tmp_path / "y.nii.gz").data.max()) == 70000


@pytest.mark.parametrize(
    "kind,array,says",
    [
        ("mask", np.full((2, 2, 2), 3, "uint8"), "a mask holds 0 and 1 alone"),
        ("labels", np.full((2, 2, 2), 0.5, "float32"), "whole numbers"),
        ("volume", np.ones((2, 2, 2, 2)), "'volume' has 3 axes, the file is"),
        ("wave", np.ones((2, 2, 2)), "cannot hold float"),
        ("volume", np.ones((2, 2, 2), "complex64"), "cannot hold complex64"),
    ],
)
def test_refusals(tmp_path, kind, array, says) -> None:
    with pytest.raises(ValueError, match=says):
        _read(kind, _file(tmp_path, array))


def test_a_trailing_axis_of_one_is_no_fourth_axis(tmp_path) -> None:
    assert _read("volume", _file(tmp_path, np.ones((2, 3, 4, 1)))).shape == (2, 3, 4)


@pytest.mark.parametrize("unit,want", [("sec", 1.5), ("msec", 0.0015), (None, None)])
def test_the_repetition_time_needs_a_unit(tmp_path, unit, want) -> None:
    nib = pytest.importorskip("nibabel")
    image = nib.Nifti1Image(np.ones((2, 2, 2, 3), "float32"), AFFINE)
    image.header.set_zooms((1.5, 2, 3, 1.5))
    image.header.set_xyzt_units("mm", unit)
    path = tmp_path / "x.nii"
    nib.save(image, path)
    found = _read("series", path).tr_s
    assert found == want if want is None else found == pytest.approx(want)
    assert _read("series", path, tr_s=2.5).tr_s == 2.5
