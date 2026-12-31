"""The patch filter settles NIfTI records from their headers, on the axes the dataset serves."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import spectramr.data.plane as plane
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.plane_spec.header_layouts import header_layouts
from spectramr.data.plane_spec.queue_guards import filter_patch_compatible_subjects
from tests.utils.nibabel_oracle import nib

_RAS = np.eye(4)
#: Voxel axes run superior, right, anterior.
_SRA = np.eye(4)[[1, 2, 0, 3]]


def _write(path: Path, chwd: tuple[int, ...], affine: np.ndarray = _RAS) -> str:
    """A file served as ``chwd``: 3-D on disk for one channel, else 4-D with channels last."""
    c, *xyz = chwd
    nib.save(nib.Nifti1Image(np.zeros(xyz if c == 1 else (*xyz, c), np.float32), affine), path)
    return str(path)


class _Counted(UniversalMRIDataset):
    """The real reader, counting the items it loads; ``serves`` maps an item to a stand-in."""

    loads: list[int]
    serves: dict[int, int]

    def __getitem__(self, idx: int) -> plane.Subject:
        self.loads.append(idx)
        return super().__getitem__(self.serves.get(idx, idx))


def _dataset(records: list[dict], transform: Callable | None = None) -> _Counted:
    paired = any("target_path" in r for r in records)
    ds = _Counted(
        records,
        io_strategy="nifti",
        paired_io_strategy="nifti" if paired else None,
        transform=transform,
        route="nifti_paired" if paired else "nifti",
    )
    ds.loads, ds.serves = [], {}
    return ds


def _kept(ds: _Counted, patch: tuple[int, ...]) -> list[int]:
    out = filter_patch_compatible_subjects(ds, patch)
    return list(range(len(ds))) if out is ds else out.kept


@pytest.mark.parametrize("affine", [_RAS, _SRA])
@pytest.mark.parametrize("chwd", [(1, 12, 20, 6), (3, 12, 20, 6), (1, 12, 20, 1)])
@pytest.mark.parametrize("slice_index", [None, 0])
def test_the_header_extent_is_the_served_extent(tmp_path, chwd, affine, slice_index) -> None:
    """Non-cubic, 4-D (channels last on disk) and permuted: the reader keeps the disk axes."""
    record = {"primary_path": _write(tmp_path / "v.nii.gz", chwd, affine)}
    if slice_index is not None:
        record["slice_index"] = slice_index
    ds = _dataset([record])
    served = ds[0]["input"].data
    ((extents, _),) = header_layouts(ds)  # ty: ignore[not-iterable]
    assert extents == [tuple(served.shape[-3:])]


@pytest.mark.parametrize("patch, fits", [((12, 20, 6), True), ((20, 12, 6), False)])
def test_volumes_that_fit_are_settled_with_one_load(tmp_path, patch, fits) -> None:
    records = [{"primary_path": _write(tmp_path / f"{i}.nii.gz", (1, 12, 20, 6))} for i in range(4)]
    ds = _dataset(records)
    assert _kept(ds, patch) == ([0, 1, 2, 3] if fits else [])
    assert ds.loads == ([0] if fits else [0, 1, 2, 3])


def test_a_short_4d_volume_is_dropped_on_depth_not_channels(tmp_path) -> None:
    shapes = [(8, 16, 16, 8), (8, 16, 16, 2), (8, 16, 16, 8)]
    ds = _dataset(
        [{"primary_path": _write(tmp_path / f"{i}.nii.gz", s)} for i, s in enumerate(shapes)]
    )
    assert _kept(ds, (16, 16, 4)) == [0, 2]
    assert ds.loads == [0, 1]


def test_a_smaller_paired_target_is_loaded_and_dropped(tmp_path) -> None:
    targets = [(1, 16, 16, 4), (1, 8, 16, 4), (1, 16, 16, 4)]
    records = [
        {
            "primary_path": _write(tmp_path / f"in{i}.nii.gz", (1, 16, 16, 4)),
            "target_path": _write(tmp_path / f"out{i}.nii.gz", s),
        }
        for i, s in enumerate(targets)
    ]
    ds = _dataset(records)
    assert _kept(ds, (16, 16, 1)) == [0, 2]
    assert ds.loads == [0, 1]


def _reoriented(subject: plane.Subject) -> plane.Subject:
    """A stand-in for a canonical reorientation: the voxel axes in world order."""
    image = subject["input"]
    order = np.abs(image.affine[:3, :3]).argmax(axis=1)
    tensor = image.data.permute(0, *(int(a) + 1 for a in order)).contiguous()
    return plane.Subject(input=plane.ScalarImage(tensor=tensor))


@pytest.mark.parametrize(
    "affine, transform",
    [
        (_SRA, _reoriented),
        (np.diag([0.5, 1.0, 1.0, 1.0]), plane.Resample((1.0, 1.0, 1.0))),
    ],
)
def test_one_shape_under_another_affine_is_checked_on_its_own(tmp_path, affine, transform) -> None:
    """Both files are 16x12x12 on disk; the transform leaves only the first 16 long."""
    records = [
        {"primary_path": _write(tmp_path / "ras.nii.gz", (1, 16, 12, 12))},
        {"primary_path": _write(tmp_path / "other.nii.gz", (1, 16, 12, 12), affine)},
    ]
    ds = _dataset(records, transform)
    assert _kept(ds, (16, 12, 12)) == [0]
    assert ds.loads == [0, 1]


def test_a_dataset_that_skips_nan_items_is_loaded_unless_every_header_fits(tmp_path) -> None:
    """Item 1 has NaNs and serves record 2 in its place, which is too small."""
    shapes = [(1, 16, 16, 4), (1, 16, 16, 4), (1, 8, 16, 4)]
    ds = _dataset(
        [{"primary_path": _write(tmp_path / f"{i}.nii.gz", s)} for i, s in enumerate(shapes)]
    )
    ds.skip_nan_samples, ds.serves = True, {1: 2}
    assert _kept(ds, (16, 16, 1)) == [0]
    assert sorted(ds.loads) == [0, 1, 2]
