"""Regression test for F10/E35 (smoke_audit_20260521 round 5) —
``queue_guards`` must drop subjects whose spatial extent is
smaller than the configured ``patch_size``.

Root cause: ``stage2_ldm_ulf_to_hf`` (and similar 3D experiments)
crashed with ``5D target_batch has a zero-sized dim: shape=(1, 1,
128, 128, 0)`` because ``plane.UniformSampler`` silently produced
empty patches when a manifest volume had fewer Z-slices than
``patch_size[2]``. The strategy's error message suggested manually
filtering the manifest; F10 implements that filter generically at
the queue-build layer.

Fix: ``queue_guards.filter_patch_compatible_subjects(dataset,
patch_size)`` reads the extent from the index records, else from the
HDF5 or NIfTI file headers, else from the loaded subject, and drops those
with any spatial extent < corresponding patch size.
Returns the original dataset unchanged when nothing was dropped
(preserves SubjectsDataset transform behavior).

Tests:
- 2-D patch_size keeps all subjects (no z constraint).
- 3-D patch_size drops subjects with insufficient z.
- Empty-result case still returns a valid dataset.
"""

from __future__ import annotations

import h5py
import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.plane_spec.queue_guards import filter_patch_compatible_subjects


def _make_subject(shape: tuple[int, int, int, int]) -> plane.Subject:
    """Build a torchio subject with a single image of the given shape."""
    return plane.Subject(image=plane.ScalarImage(tensor=torch.randn(*shape)))


def test_filter_keeps_subjects_meeting_patch_size() -> None:
    """Subjects with extent ≥ patch_size on every spatial axis must be kept."""
    subjects = [
        _make_subject((1, 256, 256, 18)),  # ample extent
        _make_subject((1, 256, 256, 32)),
        _make_subject((1, 256, 256, 18)),
    ]
    ds = plane.SubjectsDataset(subjects)
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 16))
    # No filtering needed → returns the original dataset.
    assert len(out) == 3


def test_filter_drops_short_z_volumes() -> None:
    """The 2026-05-20 stage2_ldm crash was a (..., 128, 128, 0) patch
    on a volume with insufficient z. Pinned: subjects with depth
    smaller than patch_size[2] must be dropped."""
    subjects = [
        _make_subject((1, 256, 256, 18)),  # ok
        _make_subject((1, 256, 256, 2)),  # depth=2 < patch_depth=16 → drop
        _make_subject((1, 256, 256, 32)),  # ok
    ]
    ds = plane.SubjectsDataset(subjects)
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 16))
    assert len(out) == 2, (
        f"Subjects with depth < patch_depth must be dropped; got "
        f"{len(out)} (expected 2 — the 2 ok ones)"
    )


def test_filter_drops_short_h_w_volumes() -> None:
    """Spatial extent guard must apply to H and W too, not just depth."""
    subjects = [
        _make_subject((1, 256, 256, 18)),  # ok
        _make_subject((1, 64, 256, 18)),  # H=64 < patch_h=128 → drop
        _make_subject((1, 256, 64, 18)),  # W=64 < patch_w=128 → drop
    ]
    ds = plane.SubjectsDataset(subjects)
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 16))
    assert len(out) == 1


def test_filter_returns_dataset_when_nothing_dropped() -> None:
    """When all subjects pass, return the original dataset object —
    avoids needlessly rebuilding the transform chain. This is a
    no-op-fast-path guarantee that downstream code (queue, transforms)
    sees the same dataset identity."""
    subjects = [_make_subject((1, 256, 256, 18))]
    ds = plane.SubjectsDataset(subjects)
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 16))
    assert out is ds, (
        "When no filtering is needed the original dataset must be "
        "returned unchanged (identity), to preserve transform chain."
    )


def test_filter_handles_2d_patch_size() -> None:
    """2-D patch_size (no z constraint) only checks H/W. Pin to make
    sure the dim-count handling doesn't accidentally check too many axes."""
    subjects = [
        _make_subject((1, 256, 256, 1)),  # depth=1 but 2D patch — ok
        _make_subject((1, 64, 64, 1)),  # H=W=64 < patch=128 — drop
    ]
    ds = plane.SubjectsDataset(subjects)
    out = filter_patch_compatible_subjects(
        ds,
        patch_size=(128, 128),  # 2-D
    )
    assert len(out) == 1


class _LazyShapeDataset:
    """Mimics ``UniversalMRIDataset``: exposes ``.index`` with per-record
    ``shape`` and a ``__getitem__`` that would LOAD a volume (here: raises).

    Used to pin the F-OOM 2026-06-08 fix — the patch-compatibility filter must
    read extents from the manifest ``shape`` and NEVER materialise voxel data
    when shapes are present (the old probe held all 1024 loaded subjects in a
    list → ~39 GB → host OOM at queue-build, independent of num_workers)."""

    def __init__(self, shapes):
        self.index = [{"shape": list(s), "file_id": f"v{i}"} for i, s in enumerate(shapes)]
        self.loads = 0

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):  # pragma: no cover - must NOT be called
        self.loads += 1
        raise AssertionError(
            "patch-compat filter loaded voxel data despite manifest shapes "
            "being available (F-OOM regression)"
        )


def test_fast_path_filters_from_index_shapes_without_loading():
    """The M4Raw case: 1024 volumes, 2-D patch — all compatible. Must return the
    dataset unchanged WITHOUT loading a single volume."""
    ds = _LazyShapeDataset([(18, 4, 256, 256)] * 1024)
    out = filter_patch_compatible_subjects(ds, patch_size=(256, 256, 1))
    assert out is ds
    assert ds.loads == 0, "filter must not materialise voxel data when shapes are present"
    assert len(out.index) == 1024


def test_fast_path_drops_short_hw_from_shapes():
    """H/W extent guard still applies — checked from manifest shape, no load."""
    ds = _LazyShapeDataset([(18, 4, 256, 256), (18, 4, 64, 256), (18, 4, 256, 64)])
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 1))
    assert ds.loads == 0
    assert len(out.index) == 1  # only the 256x256 volume fits a 128x128 patch


def test_fast_path_drops_short_depth_for_3d():
    """Depth (slice) guard applies for 3-D patches, from the leading shape dim."""
    ds = _LazyShapeDataset([(18, 4, 256, 256), (2, 4, 256, 256)])
    out = filter_patch_compatible_subjects(ds, patch_size=(128, 128, 16))
    assert ds.loads == 0
    assert len(out.index) == 1  # depth-2 volume dropped (2 < 16)


def test_filter_reads_nifti_manifest_shape_as_chwd() -> None:
    """NIfTI records store [C, H, W, D]: a 3-D patch must compare against D, not C or W."""
    ds = _LazyShapeDataset([(1, 128, 128, 56), (1, 128, 128, 8)])
    for r in ds.index:
        r["primary_path"] = f"{r['file_id']}.nii.gz"
    out = filter_patch_compatible_subjects(ds, (64, 64, 16))
    assert [r["file_id"] for r in out.index] == ["v0"]
    assert ds.loads == 0


def test_require_a_subject_fits_names_the_patch_when_every_subject_is_dropped() -> None:
    from spectramr.data.plane_spec.queue_guards import require_a_subject_fits

    with pytest.raises(
        ValueError, match=r"All 2 validation subject\(s\).*patch_size=\(64, 64, 64\)"
    ):
        require_a_subject_fits("validation", 2, [], (64, 64, 64))


def test_require_a_subject_fits_is_silent_when_a_subject_survives() -> None:
    from spectramr.data.plane_spec.queue_guards import require_a_subject_fits

    ds = plane.SubjectsDataset([_make_subject((1, 256, 256, 18))])
    require_a_subject_fits("train", 2, ds, (64, 64, 16))


def test_patch_fit_checks_only_depth_when_smaller_slices_are_padded() -> None:
    from spectramr.data.plane_spec.queue_guards import patch_fit

    assert patch_fit((64, 64, 4), pads_smaller_slices=False) == (64, 64, 4)
    assert patch_fit((64, 64), pads_smaller_slices=True) == (1, 1, 1)
    assert patch_fit((64, 64, 4), pads_smaller_slices=True) == (1, 1, 4)


def test_an_epoch_shorter_than_one_batch_is_refused() -> None:
    from spectramr.data.plane_spec.queue_guards import require_batches_per_epoch

    with pytest.raises(ValueError, match="ZERO batches"):
        require_batches_per_epoch([0, 1], samples_per_volume=1, batch_size=3)
    require_batches_per_epoch([0, 1], samples_per_volume=2, batch_size=3)
    require_batches_per_epoch(iter(()), samples_per_volume=1, batch_size=3)  # unsized: unknowable


class _WrappingDataset(torch.utils.data.Dataset):
    """``__getitem__`` wraps ``idx`` modulo the pool, like the unpaired-domain datasets."""

    def __init__(self, subjects):
        self.subjects = subjects
        self.calls = 0

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        self.calls += 1
        if self.calls > 10 * len(self.subjects):
            raise AssertionError("filter kept indexing past len(dataset)")
        return self.subjects[idx % len(self.subjects)]


def test_filter_terminates_on_a_modulo_wrapping_dataset() -> None:
    """Python's legacy iteration stops only on IndexError, which a wrapping dataset never raises."""
    ds = _WrappingDataset([_make_subject((1, 32, 32, 4)), _make_subject((1, 8, 32, 4))])
    out = filter_patch_compatible_subjects(
        ds, patch_size=(16, 16, 1), subjects_dataset=plane.SubjectsDataset
    )
    assert len(out) == 1
    assert ds.calls == 2


class _UnsizedDataset:
    """Index protocol only: ``len()`` raises, iteration ends on IndexError."""

    def __init__(self, subjects):
        self.subjects = subjects

    def __len__(self):
        raise TypeError("length is not knowable for a streaming dataset")

    def __getitem__(self, idx):
        return self.subjects[idx]


def test_filter_walks_a_dataset_without_a_length() -> None:
    ds = _UnsizedDataset([_make_subject((1, 32, 32, 4)), _make_subject((1, 8, 32, 4))])
    out = filter_patch_compatible_subjects(
        ds, patch_size=(16, 16, 1), subjects_dataset=plane.SubjectsDataset
    )
    assert len(out) == 1


def test_kept_subjects_are_transformed_once_and_loaded_on_demand() -> None:
    def double(subject):
        subject["image"].set_data(subject["image"].data * 2)
        return subject

    subjects = [_make_subject((1, 8, 32, 4)), _make_subject((1, 32, 32, 4))]
    raw = subjects[1]["image"].data.clone()
    out = filter_patch_compatible_subjects(
        plane.SubjectsDataset(subjects, transform=double), patch_size=(16, 16, 1)
    )
    assert len(out) == len(out.dry_iter()) == 1
    assert torch.equal(out[0]["image"].data, raw * 2)


def test_record_fits_reads_the_extent_the_record_layout_names() -> None:
    from spectramr.data.plane_spec.queue_guards import record_fits

    raw = {"shape": [3, 2, 16, 16], "primary_path": "a.h5"}
    nifti = {"shape": [1, 16, 16, 3], "primary_path": "a.nii.gz"}
    assert record_fits(raw, (16, 16)) and record_fits(nifti, (16, 16, 3))
    assert not record_fits(raw, (16, 17)) and not record_fits(nifti, (16, 16, 4))


def test_require_dry_iter_fails_loud_for_dataset_without_it() -> None:
    """A queued dataset lacking ``dry_iter`` must fail at build, not mid-training."""
    from spectramr.data.plane_spec.queue_guards import require_dry_iter

    class _NoDryIter:
        def __len__(self) -> int:
            return 1

    with pytest.raises(TypeError, match="dry_iter"):
        require_dry_iter(_NoDryIter(), "train")

    class _HasDryIter(_NoDryIter):
        def dry_iter(self) -> list:
            return []

    require_dry_iter(_HasDryIter(), "validation")


class _HeaderDataset:
    """Records with a path and no ``shape``, as manifest v1 leaves them; counts voxel loads."""

    def __init__(self, tmp_path, shapes, served=None):
        self.index, self.loads = [], []
        self.served = served or [(c, h, w, s) for s, c, h, w in shapes]
        for i, shape in enumerate(shapes):
            path = tmp_path / f"v{i}.h5"
            with h5py.File(path, "w") as f:
                f.create_dataset("kspace", shape=shape, dtype="complex64")
            self.index.append({"primary_path": str(path), "file_id": f"v{i}"})

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        self.loads.append(i)
        return _make_subject(self.served[i])


def test_headers_settle_the_fit_with_one_subject_loaded(tmp_path) -> None:
    ds = _HeaderDataset(tmp_path, [(3, 2, 16, 16)] * 6)
    assert filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1)) is ds
    assert ds.loads == [0]


@pytest.mark.parametrize("served_h, kept", [(16, 2), (8, 1)])
def test_only_a_subject_its_header_does_not_settle_is_loaded(tmp_path, served_h, kept) -> None:
    """The second file is small on disk; its transform pads it to the patch, or does not."""
    ds = _HeaderDataset(
        tmp_path, [(3, 2, 16, 16), (3, 2, 8, 16)], [(2, 16, 16, 3), (2, served_h, 16, 3)]
    )
    assert len(filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1))) == kept
    assert ds.loads == [0, 1]


def test_small_files_padded_to_the_patch_are_settled_with_one_load(tmp_path) -> None:
    ds = _HeaderDataset(tmp_path, [(3, 2, 8, 16)] * 4, [(2, 16, 16, 3)] * 4)
    assert filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1)) is ds
    assert ds.loads == [0]


def test_one_subject_is_loaded_per_distinct_header_shape(tmp_path) -> None:
    """The second matrix fits by its header, and what is served of it does not."""
    ds = _HeaderDataset(tmp_path, [(3, 2, 16, 16), (3, 2, 32, 16)], [(2, 16, 16, 3), (2, 8, 16, 3)])
    assert len(filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1))) == 1


def test_a_file_without_a_readable_header_is_loaded(tmp_path) -> None:
    ds = _HeaderDataset(tmp_path, [(3, 2, 16, 16)] * 2)
    for record in ds.index:
        bad = tmp_path / f"{record['file_id']}.nii.gz"
        bad.write_bytes(b"not a volume")
        record["primary_path"] = str(bad)
    assert filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1)) is ds
    assert ds.loads == [0, 1]


def test_a_transform_that_crops_below_the_patch_is_still_caught(tmp_path) -> None:
    """Every header fits; what the dataset serves does not."""
    ds = _HeaderDataset(tmp_path, [(3, 2, 16, 16)] * 2, [(2, 8, 8, 3), (2, 16, 16, 3)])
    assert len(filter_patch_compatible_subjects(ds, patch_size=(16, 16, 1))) == 1


def test_one_slice_of_a_deep_volume_does_not_fit_a_3d_patch_by_its_header(tmp_path) -> None:
    ds = _HeaderDataset(tmp_path, [(8, 2, 16, 16)] * 2, [(2, 16, 16, 1), (2, 16, 16, 8)])
    ds.index[0]["slice_index"] = 2
    assert len(filter_patch_compatible_subjects(ds, patch_size=(16, 16, 4))) == 1
