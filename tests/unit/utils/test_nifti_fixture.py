"""The NIfTI fixture writes what nibabel writes, so the tests that moved off nibabel read the same files."""

import gzip

import numpy as np
import pytest

from tests.utils import nifti_fixture as nii
from tests.utils.nibabel_oracle import nib

AFFINE = np.diag([1.5, 2.0, 3.0, 1.0])


def _body(path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


@pytest.mark.differential
@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint8, np.complex64])
def test_the_bytes_equal_nibabels(tmp_path, dtype):
    x = (np.random.default_rng(0).random((4, 5, 3)) * 100).astype(dtype)
    nii.save(nii.Nifti1Image(x, AFFINE), tmp_path / "ours.nii")
    nib.save(nib.Nifti1Image(x, AFFINE), tmp_path / "ref.nii")
    assert (tmp_path / "ours.nii").read_bytes() == (tmp_path / "ref.nii").read_bytes()


@pytest.mark.differential
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_scaling_and_zooms_equal_nibabels(tmp_path, suffix):
    x = (np.random.default_rng(1).random((4, 5, 3)) * 100).astype(np.int16)
    ours = nii.Nifti1Image(x, AFFINE)
    ours.header.set_slope_inter(0.37, 1.1)
    ours.header.set_zooms((1.0, 1.0, 1.0))
    nii.save(ours, tmp_path / f"ours{suffix}")
    ref = nib.Nifti1Image(x, AFFINE)
    ref.header.set_slope_inter(0.37, 1.1)
    ref.header.set_zooms((1.0, 1.0, 1.0))
    nib.save(ref, tmp_path / f"ref{suffix}")
    assert _body(tmp_path / f"ours{suffix}") == _body(tmp_path / f"ref{suffix}")


def test_the_read_back_carries_the_header_reads(tmp_path):
    nii.save(nii.Nifti1Image(np.zeros((3, 4, 2), np.int16), AFFINE), tmp_path / "v.nii.gz")
    image = nii.load(tmp_path / "v.nii.gz")
    assert image.shape == (3, 4, 2) and image.get_data_dtype() == np.int16
    assert image.header.get_zooms() == (1.5, 2.0, 3.0)
    np.testing.assert_array_equal(image.affine, AFFINE)
    assert image.get_fdata().dtype == np.float64
