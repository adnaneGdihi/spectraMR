"""``io_strategies.load_tensor_from_file``, the multi-format reader (audit-16 F2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.io_strategies import load_tensor_from_file


def test_load_pt_tensor(tmp_path) -> None:
    p = tmp_path / "x.pt"
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torch.save(expected, p)
    out = load_tensor_from_file(p)
    assert torch.equal(out, expected)


def test_load_npy_tensor(tmp_path) -> None:
    p = tmp_path / "x.npy"
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.save(p, arr)
    out = load_tensor_from_file(p)
    assert torch.equal(out, torch.from_numpy(arr))


def test_load_h5_tensor(tmp_path) -> None:
    from tests.utils import h5_fixture as h5fx
    p = tmp_path / "x.h5"
    arr = np.arange(8, dtype=np.float32).reshape(2, 4)
    with h5fx.File(p, "w") as f:
        f.create_dataset("data", data=arr)
    out = load_tensor_from_file(p)
    assert torch.equal(out, torch.from_numpy(arr))


def test_load_h5_respects_key_preference(tmp_path) -> None:
    """Review 2026-07-01: ``h5_keys`` selects the first PRESENT key so inference
    (which prefers ``kspace`` over ``reconstruction_*``) can route through this
    SSOT loader instead of its own inline h5py reader."""
    from tests.utils import h5_fixture as h5fx
    p = tmp_path / "multi.h5"
    ksp = np.arange(6, dtype=np.float32).reshape(2, 3)
    rec = np.zeros((2, 3), dtype=np.float32)
    with h5fx.File(p, "w") as f:
        # Insert reconstruction_rss FIRST to prove precedence beats insertion order.
        f.create_dataset("reconstruction_rss", data=rec)
        f.create_dataset("kspace", data=ksp)
    out = load_tensor_from_file(p, h5_keys=("kspace", "reconstruction_rss", "data"))
    assert torch.equal(out, torch.from_numpy(ksp))


def test_load_h5_falls_back_to_first_key_when_no_preference_matches(tmp_path) -> None:
    from tests.utils import h5_fixture as h5fx
    p = tmp_path / "one.h5"
    arr = np.arange(4, dtype=np.float32).reshape(2, 2)
    with h5fx.File(p, "w") as f:
        f.create_dataset("only", data=arr)
    out = load_tensor_from_file(p, h5_keys=("kspace", "data"))  # none present
    assert torch.equal(out, torch.from_numpy(arr))


def test_load_hdf5_extension_supported(tmp_path) -> None:
    """``.hdf5`` must load identically to ``.h5`` (inference used ``.hdf5``)."""
    from tests.utils import h5_fixture as h5fx
    p = tmp_path / "x.hdf5"
    arr = np.arange(4, dtype=np.float32).reshape(2, 2)
    with h5fx.File(p, "w") as f:
        f.create_dataset("data", data=arr)
    out = load_tensor_from_file(p)
    assert torch.equal(out, torch.from_numpy(arr))


def test_unsupported_format_raises(tmp_path) -> None:
    p = tmp_path / "x.txt"
    p.write_text("not a tensor")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_tensor_from_file(p)


def test_load_nii_gz_tensor(tmp_path) -> None:
    """IOM-001: a real ``.nii.gz`` path normalises to ``.nii.gz`` and loads."""
    from tests.utils import nifti_fixture as nii
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    img = nii.Nifti1Image(arr, affine=np.eye(4))
    p = tmp_path / "vol.nii.gz"
    nii.save(img, str(p))
    out = load_tensor_from_file(p)
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.from_numpy(arr).float())


def test_unsupported_gz_raises(tmp_path) -> None:
    """IOM-001: an unrelated ``.gz`` (e.g. ``.tar.gz``) must NOT route to nibabel."""
    p = tmp_path / "x.tar.gz"
    p.write_bytes(b"\x1f\x8b\x08\x00not a nifti")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_tensor_from_file(p)


@pytest.mark.parametrize("suffix", [".pt", ".pth"])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.bfloat16, torch.int64])
def test_read_tensor_native_equals_torch_load(tmp_path, suffix, dtype) -> None:
    from spectramr.data.io_strategies import read_tensor_native

    t = (torch.rand(2, 5, 6) > 0.5).to(dtype)
    torch.save(t, tmp_path / f"p{suffix}")
    got = read_tensor_native(tmp_path / f"p{suffix}")
    assert got.dtype == t.dtype and torch.equal(got, t)
