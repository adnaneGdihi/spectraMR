"""Unit tests for SliceDataset.

Tests the pure-logic portions that do not require real .npy data on disk:
  - extract_contrast_from_filename: canonical contrast extraction.
  - CONTRAST_TO_IDX: completeness and collision-free.
  - SliceDataset construction validation.
  - __len__ with file_list.
  - __getitem__ key/shape contract using tiny synthetic temp .npy files.
  - Unknown contrast falls back to 'unknown'.

Real-dataset tests (scanning a directory) are marked skip because the
cluster data path is not available in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data import plane as tio
from spectramr.data.index.contrasts import CONTRAST_TO_IDX, extract_contrast_from_filename
from spectramr.data.plane.subject import Subject

# ── extract_contrast_from_filename ───────────────────────────────────────────


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("sub-0015_FLAIR_slice084.npy", "FLAIR"),
        ("sub-001_T1w_slice01.npy", "T1w"),
        ("sub-001_T2w_slice10.npy", "T2w"),
        ("sub-001_DWI_slice05.npy", "DWI"),
        ("sub-001_PD_slice03.npy", "PD"),
        ("sub-001_T1_slice01.npy", "T1w"),  # alias → T1w
        ("sub-001_T2_slice01.npy", "T2w"),  # alias → T2w
        ("sub-001_nocontrast_slice01.npy", "unknown"),
    ],
    ids=["FLAIR", "T1w", "T2w", "DWI", "PD", "T1-alias", "T2-alias", "unknown"],
)
def test_extract_contrast_from_filename(filename: str, expected: str) -> None:
    assert extract_contrast_from_filename(filename) == expected


# ── CONTRAST_TO_IDX ───────────────────────────────────────────────────────────


def test_contrast_to_idx_contains_unknown() -> None:
    assert "unknown" in CONTRAST_TO_IDX


def test_contrast_to_idx_values_are_unique() -> None:
    values = list(CONTRAST_TO_IDX.values())
    assert len(values) == len(set(values)), "Duplicate indices in CONTRAST_TO_IDX"


# ── SliceDataset construction ─────────────────────────────────────────────────


def _make_npy_files(tmp_path: Path, n: int = 3, h: int = 16, w: int = 16) -> list[str]:
    files = []
    for i in range(n):
        arr = np.random.rand(2, h, w).astype(np.float32)
        p = tmp_path / f"sub-{i:04d}_T2w_slice{i:03d}.npy"
        np.save(str(p), arr)
        files.append(str(p))
    return files


def test_canary_construction_with_file_list(tmp_path: Path) -> None:
    files = _make_npy_files(tmp_path, n=3)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    ds = SliceDataset(file_list=files)
    assert len(ds) == 3


def test_construction_raises_on_empty_file_list() -> None:
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    with pytest.raises(RuntimeError, match="No .npy files found"):
        SliceDataset(file_list=[])


def test_construction_requires_data_dir_or_file_list() -> None:
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    with pytest.raises((ValueError, RuntimeError)):
        SliceDataset()  # neither data_dir nor file_list


# ── __getitem__ key/shape contract ────────────────────────────────────────────


def test_getitem_has_input_and_target_keys(tmp_path: Path) -> None:
    files = _make_npy_files(tmp_path, n=2)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    ds = SliceDataset(file_list=files)
    item = ds[0]
    assert "input" in item
    assert "target" in item


def test_getitem_transform_failure_raises_not_silently_skipped(
    tmp_path: Path,
) -> None:
    """A failing transform must surface, never return the untransformed subject.

    Silently returning untransformed data trains on unnormalized / unaugmented
    input while looking healthy -- CLAUDE.md pitfall #16 (facade). Dataloader
    hardening regression (2026-07-17).
    """
    files = _make_npy_files(tmp_path, n=1)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    def _boom(_subject: object) -> object:
        raise ValueError("transform boom")

    ds = SliceDataset(file_list=files, transform=_boom)
    with pytest.raises(RuntimeError, match=r"[Tt]ransform"):
        ds[0]


def test_getitem_input_output_shapes(tmp_path: Path) -> None:
    """Each slice is (2, H, W); after split input=[1,H,W,1], target=[1,H,W,1]."""
    files = _make_npy_files(tmp_path, n=2, h=16, w=16)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    ds = SliceDataset(file_list=files)
    item = ds[0]
    assert item["input"].data.shape == (1, 16, 16, 1)
    assert item["target"].data.shape == (1, 16, 16, 1)


def test_getitem_extracts_contrast(tmp_path: Path) -> None:
    files = _make_npy_files(tmp_path, n=2)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    ds = SliceDataset(file_list=files)
    item = ds[0]
    assert item["contrast"] == "T2w"


def test_getitem_bad_npy_shape_raises(tmp_path: Path) -> None:
    """Shape [3, H, W] is invalid (expected [2, H, W])."""
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    bad = tmp_path / "sub-0001_T1w_slice001.npy"
    np.save(str(bad), np.random.rand(3, 8, 8).astype(np.float32))
    ds = SliceDataset(file_list=[str(bad)])
    with pytest.raises(ValueError, match="Expected shape"):
        ds[0]


# ── SliceVolumeDataset (3D-volume → per-2D-slice wrapper) ──────────────────────
#
# Pins the stage-1 LDM VAE fix (2026-06-22): a 2D AutoencoderKL fed a whole
# [C,H,W,D] volume crashes in conv2d. The wrapper expands each volume into D
# depth-1 [C,H,W,1] slice samples so batch_size=1 = one slice (no OOM).

from spectramr.data.plane.datasets.slice_volume import SliceVolumeDataset  # noqa: E402


class _MockVolumeBase:
    """Minimal volumetric base: input/target [C=1,H,W,D]; slice k has value k
    (input) / k+100 (target) so sliced content is verifiable."""

    def __init__(
        self, depths: list[int], with_shape: bool = False, hw: int = 4
    ) -> None:
        self.index: list[dict] = []
        self._vols: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.load_count = 0
        for i, d in enumerate(depths):
            rec: dict = {"primary_path": f"/no/such/vol{i}.nii", "file_id": f"vol{i}"}
            if with_shape:
                rec["shape"] = [1, hw, hw, d]
            self.index.append(rec)
            base = torch.arange(d).float().view(1, 1, 1, d).expand(1, hw, hw, d).clone()
            self._vols.append((base, base + 100.0))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> tio.Subject:
        self.load_count += 1
        vin, vtg = self._vols[i]
        return tio.Subject(
            input=tio.ScalarImage(tensor=vin),
            target=tio.ScalarImage(tensor=vtg),
            file_id=self.index[i]["file_id"],
            path=self.index[i]["primary_path"],
        )


def test_slice_volume_expands_volume_to_slices() -> None:
    base = _MockVolumeBase([5], with_shape=True)
    ds = SliceVolumeDataset(base)
    assert len(ds) == 5  # one depth-5 volume → 5 slices


def test_slice_volume_total_across_volumes() -> None:
    base = _MockVolumeBase([3, 4, 2], with_shape=True)
    ds = SliceVolumeDataset(base)
    assert len(ds) == 9  # 3 + 4 + 2


def test_slice_volume_depth_from_shape_avoids_load_at_init() -> None:
    base = _MockVolumeBase([4, 4], with_shape=True)
    SliceVolumeDataset(base)
    assert base.load_count == 0  # shape metadata → no volume materialised at init


def test_slice_volume_requires_base_index() -> None:
    class _NoIndex:
        def __len__(self) -> int:
            return 0

        def __getitem__(self, i):  # pragma: no cover
            raise NotImplementedError

    with pytest.raises(AttributeError, match="expose `.index`"):
        SliceVolumeDataset(_NoIndex())


# ---------------------------------------------------------------------------
# dry_iter() — TorchIO Queue compatibility (regression: slat_slab crash,
# 2026-06-22 "'SliceVolumeDataset' object has no attribute 'dry_iter'")
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Axis canonicalisation — regression: sub-0011 T1w stored [C, D, H, W]
# (slice axis permuted into H) crashed the stage-1 VAE (2026-06-22).
# ---------------------------------------------------------------------------


# ── slab_depth > 1 (thin-slab windows for 3D slab models) ─────────────────────


def test_slice_volume_slab_depth_windows_non_overlapping() -> None:
    base = _MockVolumeBase([6], with_shape=True)
    ds = SliceVolumeDataset(base, slab_depth=3)
    assert len(ds) == 2  # depth 6 / slab 3 = 2 non-overlapping windows


def test_slice_volume_slab_drops_trailing_partial() -> None:
    base = _MockVolumeBase([7], with_shape=True)
    ds = SliceVolumeDataset(base, slab_depth=3)
    assert len(ds) == 2  # 7 // 3 = 2 windows; the 7th slice is dropped


def test_slice_volume_slab_depth_exceeds_volume_raises() -> None:
    base = _MockVolumeBase([2], with_shape=True)
    with pytest.raises(ValueError, match="cannot form a window"):
        SliceVolumeDataset(base, slab_depth=3)


def test_slice_volume_invalid_slab_depth_raises() -> None:
    base = _MockVolumeBase([4], with_shape=True)
    with pytest.raises(ValueError, match="slab_depth must be >= 1"):
        SliceVolumeDataset(base, slab_depth=0)


# ── WS2: cache_size lever (no numerics change; fewer whole-volume re-decodes) ──


# ── header path: windows are counted on the depth of the item that is served ──


class _HeaderOnlyBase:
    def __init__(self, paths: list[Path]) -> None:
        self.index = [{"path": str(p)} for p in paths]


def _nifti(tmp_path: Path, name: str, shape: tuple[int, ...]) -> Path:
    from tests.utils import nifti_fixture as nii

    path = tmp_path / name
    nii.save(nii.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(path))
    return path


def test_header_path_3d_window_map_unchanged(tmp_path: Path) -> None:
    ds = SliceVolumeDataset(_HeaderOnlyBase([_nifti(tmp_path, "v.nii", (8, 8, 5))]), slab_depth=2)
    assert ds._index_map == [(0, 0), (0, 2)]


def test_header_path_2d_file_is_one_depth_one_item(tmp_path: Path) -> None:
    ds = SliceVolumeDataset(_HeaderOnlyBase([_nifti(tmp_path, "v.nii", (8, 6))]))
    assert ds._index_map == [(0, 0)]


def test_header_path_4d_file_counts_on_spatial_depth_not_channels(tmp_path: Path) -> None:
    ds = SliceVolumeDataset(_HeaderOnlyBase([_nifti(tmp_path, "v.nii", (8, 8, 5, 3))]))
    assert ds._index_map == [(0, w) for w in range(5)]


def test_getitem_returns_torchio_subject(tmp_path: Path) -> None:
    files = _make_npy_files(tmp_path, n=2)
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    ds = SliceDataset(file_list=files)
    item = ds[0]
    assert isinstance(item, Subject)


def test_dry_iter_returns_one_stub_subject_per_window() -> None:
    base = _MockVolumeBase([4, 6], with_shape=True)  # 4 + 6 = 10 windows
    ds = SliceVolumeDataset(base)
    subjects = ds.dry_iter()
    assert isinstance(subjects, list)
    assert len(subjects) == len(ds) == 10
    assert all(isinstance(s, Subject) for s in subjects)
    # built from metadata only — no voxel load (Queue calls this to size epochs)
    assert base.load_count == 0
