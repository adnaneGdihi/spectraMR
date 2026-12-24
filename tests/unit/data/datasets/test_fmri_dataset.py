"""Unit tests for FMRIVolumeDataset load-failure handling.

A file whose I/O fails must NOT be silently replaced by an all-zeros volume —
that trains the model on fabricated data while looking healthy (pitfall #9/#16,
the same zero-fill facade removed from m4raw_dataset). ``__getitem__`` raises.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from spectramr.data.plane.datasets.fmri_volume import FMRIVolumeDataset  # noqa: E402


def _write_valid_npy(path: Path) -> None:
    np.save(path, np.random.rand(4, 8, 8, 1).astype("float32"))


def test_valid_volume_loads(tmp_path: Path) -> None:
    _write_valid_npy(tmp_path / "vol_a.npy")
    ds = FMRIVolumeDataset(tmp_path)
    assert len(ds) == 1
    sample = ds[0]
    assert "image" in sample


def test_corrupt_volume_raises_not_zero_fill(tmp_path: Path) -> None:
    """A ``.npy`` that fails to load must raise, not yield a zeros placeholder."""
    bad = tmp_path / "corrupt.npy"
    bad.write_bytes(b"not a valid npy header")
    ds = FMRIVolumeDataset(tmp_path)
    assert len(ds) == 1
    with pytest.raises(RuntimeError, match="corrupt|failed|load"):
        _ = ds[0]


def test_unreadable_volume_raises_naming_the_path(tmp_path) -> None:
    """A corrupt BOLD file raises with its path; it is not reported as None."""
    import pytest

    from spectramr.data.plane.datasets.fmri_volume import FMRIVolumeDataset

    bad = tmp_path / "bad.npy"
    bad.write_bytes(b"not a numpy file")
    ds = FMRIVolumeDataset(tmp_path)
    with pytest.raises(RuntimeError, match=r"bad\.npy"):
        ds[0]


def test_unreadable_grid_raises_instead_of_using_default(tmp_path) -> None:
    """A present but corrupt surface grid raises; only an absent grid means 'no companion'."""
    import numpy as np
    import pytest

    from spectramr.data.plane.datasets.cortical_surface import CorticalSurfaceDataset

    np.save(tmp_path / "vol.npy", np.zeros((4, 8, 8, 1), dtype="float32"))
    (tmp_path / "vol_cortex_flatten.npy").write_bytes(b"corrupt")
    ds = CorticalSurfaceDataset(tmp_path)
    with pytest.raises(OSError, match="npy"):
        ds[0]
