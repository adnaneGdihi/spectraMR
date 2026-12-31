"""A NIfTI file and a DICOM volume of the same voxels state one shape and one affine."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.readers.volume_geometry import shape_and_affine, states_place, volume_places
from tests.unit.data.builders import _dicom_study as made
from tests.utils import nifti_fixture as nii


def test_the_two_formats_agree(tmp_path):
    folder = made.two_echoes(tmp_path / "T1", 3)
    shape, affine = shape_and_affine(folder, "echo2")
    file = tmp_path / "a.nii.gz"
    nii.save(nii.Nifti1Image(made.stored(folder, 20.0), affine), str(file))
    assert shape == (made.COLUMNS, made.ROWS, made.SLICES) == shape_and_affine(file)[0]
    np.testing.assert_allclose(shape_and_affine(file)[1], affine, atol=1e-5)
    assert states_place(folder) and states_place(file) and not states_place(tmp_path / "a.h5")
    keys = [
        (str(file), None),
        (str(folder), "echo2"),
        (str(folder), "b0"),
        (str(tmp_path / "x.nii"), None),
    ]
    found = volume_places(keys)
    assert found[keys[0]][0] == found[keys[1]][0] == shape  # ty: ignore[not-subscriptable]
    assert found[keys[2]] is None and found[keys[3]] is None  # the load raises the file's own error


def test_an_unknown_volume_is_refused_with_the_names_there_are(tmp_path):
    folder = made.two_echoes(tmp_path / "T1", 3)
    with pytest.raises(ValueError, match=r"names no volume 'b0'; it holds echo\d, echo\d"):
        shape_and_affine(folder, "b0")
