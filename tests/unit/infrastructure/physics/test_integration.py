"""``load_coil_sensitivity_maps`` reads through the facade and keeps a complex map's phase."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.integration import load_coil_sensitivity_maps
from tests.utils import h5_fixture as h5fx
from tests.utils.nifti_fixture import save_nifti

_COMPLEX = (np.arange(24).reshape(2, 3, 4) * (1 + 2j)).astype(np.complex64)


def test_a_complex_npy_keeps_its_imaginary_part(tmp_path) -> None:
    np.save(tmp_path / "s.npy", _COMPLEX)
    assert torch.equal(
        load_coil_sensitivity_maps(str(tmp_path / "s.npy")), torch.from_numpy(_COMPLEX)
    )


def test_a_nii_gz_suffix_is_read_not_refused(tmp_path) -> None:
    save_nifti(tmp_path / "s.nii.gz", np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    out = load_coil_sensitivity_maps(str(tmp_path / "s.nii.gz"))
    assert out.is_complex() and out.shape == (2, 3, 4)


def test_the_first_preferred_h5_key_wins(tmp_path) -> None:
    h5fx.write(tmp_path / "s.h5", {"data": _COMPLEX * 0, "sens": _COMPLEX, "other": _COMPLEX * 2})
    assert torch.equal(
        load_coil_sensitivity_maps(str(tmp_path / "s.h5")), torch.from_numpy(_COMPLEX)
    )


def test_an_h5_with_no_preferred_key_among_several_raises(tmp_path) -> None:
    h5fx.write(tmp_path / "s.h5", {"a": _COMPLEX, "b": _COMPLEX})
    with pytest.raises(ValueError, match="refusing to guess"):
        load_coil_sensitivity_maps(str(tmp_path / "s.h5"))


def test_a_missing_file_and_a_low_rank_map_raise(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_coil_sensitivity_maps(str(tmp_path / "absent.npy"))
    np.save(tmp_path / "flat.npy", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match=">= 3 dims"):
        load_coil_sensitivity_maps(str(tmp_path / "flat.npy"))
