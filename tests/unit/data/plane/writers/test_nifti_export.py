"""The plane NIfTI export writes: the refusals and messages and the files equal the digests of
what ``data/nifti_export.py`` wrote through the retired Python writer (``owner_frozen.json``);
the bytes inflate to nibabel's, bar the f32 quaternion (README rows 1, 2)."""

from __future__ import annotations

import gzip

import numpy as np
import pytest
import torch

from spectramr.data.nifti_export import VoxelGeometry
from spectramr.data.plane.writers import nifti_export as plane
from tests.unit.data.plane.writers._frozen import digest, frozen
from tests.utils.nibabel_oracle import nib

pytestmark = pytest.mark.unit


def _geom(s=4, h=6, w=5):
    return VoxelGeometry(
        slice_mm=5.0,
        row_mm=0.7,
        col_mm=0.5,
        n_slices=s,
        rows=h,
        cols=w,
        slice_gap_assumed_zero=True,
        source="test",
    )


def _bytes(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.name.endswith(".gz") else raw


def observe_write(module, root, fn, suffix):
    vol = torch.from_numpy(np.random.default_rng(0).standard_normal((4, 6, 5)))
    try:
        got = getattr(module, fn)(root / f"v{suffix}", vol, _geom())
    except ValueError as e:
        return str(e)
    img = nib.load(got)
    raw = _bytes(got)
    return {
        "data": np.asarray(img.get_fdata()),
        "dtype": img.get_data_dtype(),
        "affine": img.affine,
        "zooms": img.header.get_zooms(),
        "bytes": raw[:256] + raw[268:],  # bytes 256..268: the f32 quaternion
    }


@pytest.mark.differential
@pytest.mark.parametrize("fn", ["write_slice_first_nifti", "write_slice_last_nifti"])
@pytest.mark.parametrize("suffix", [".nii.gz", ".nii"])
def test_files_equal_the_frozen_owner_files(tmp_path, fn, suffix):
    key = f"nifti_export[{fn},{suffix}]"
    assert digest(observe_write(plane, tmp_path / "p", fn, suffix)) == frozen(key)


REFUSALS = [
    ("write_slice_first_nifti", "v.nii", torch.zeros(4, 6, 5)),
    ("write_slice_first_nifti", "v.mgz", torch.zeros(4, 6, 5)),
    ("write_slice_first_nifti", "v.nii.gz", torch.zeros(4, 6)),
    ("write_slice_first_nifti", "v.nii.gz", torch.zeros(3, 6, 5)),
    ("write_slice_first_nifti", "v.nii.gz", torch.full((4, 6, 5), float("nan"))),
    ("write_slice_last_nifti", "v.h5", torch.zeros(4, 6, 5)),
    ("write_slice_last_nifti", "v.nii", torch.zeros(4, 6, 4)),
    ("write_slice_last_nifti", "v.nii", torch.full((4, 6, 5), float("inf"))),
]


def observe_refusal(module, root, index):
    fn, name, vol = REFUSALS[index]
    with pytest.raises(ValueError) as got:
        getattr(module, fn)(root / name, vol, _geom())
    return str(got.value)


@pytest.mark.parametrize("index", range(len(REFUSALS)))
def test_refusals_equal_the_frozen_owner_refusals(tmp_path, index):
    got = observe_refusal(plane, tmp_path / "p", index)
    assert digest(got) == frozen(f"nifti_export_refusal[{index}]")
    assert not (tmp_path / "p").exists()
