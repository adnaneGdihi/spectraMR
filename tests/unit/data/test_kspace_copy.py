"""``read_kspace`` and ``write_kspace_copy``, the M4Raw k-space read and file copy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.kspace_copy import read_kspace, write_kspace_copy
from tests.fixtures import m4raw_phantom as ph
from tests.utils import h5_fixture as h5fx


@pytest.mark.parametrize("storage", ["complex128", "real_imag"])
def test_read_kspace_equals_the_direct_h5py_read(tmp_path: Path, storage: str) -> None:
    rng = np.random.default_rng(0)
    k = rng.standard_normal((3, 2, 8, 6)) + 1j * rng.standard_normal((3, 2, 8, 6))
    stored = k if storage == "complex128" else np.stack([k.real, k.imag], -1)
    p = tmp_path / "k.h5"
    with h5fx.File(p, "w") as f:
        f["kspace"] = stored
    with h5fx.File(p, "r") as f:
        array = f["kspace"][()]
    if np.iscomplexobj(array):
        want = torch.from_numpy(array.astype(np.complex64))
    else:
        want = torch.view_as_complex(torch.from_numpy(np.ascontiguousarray(array, np.float32)))
    got = read_kspace(p)
    assert got.dtype == want.dtype and torch.equal(got, want)


@pytest.mark.parametrize("real_storage", [False, True])
def test_the_copy_replaces_kspace_in_the_source_storage_and_stamps_attrs(
    tmp_path: Path, real_storage: bool
) -> None:
    src = tmp_path / "src.h5"
    ph.write(src, ph.phantom(1.0), real_storage=real_storage)
    new = torch.zeros(ph.SLICES, 4, ph.SIZE, ph.SIZE, dtype=torch.complex64)
    dest = tmp_path / "out" / "dst.h5"
    write_kspace_copy(src, dest, new, {"stamp": "x"})
    with h5fx.File(src) as a, h5fx.File(dest) as b:
        assert b["kspace"].dtype == a["kspace"].dtype
        assert not np.any(b["kspace"][()])
        assert b.attrs["stamp"] == "x"


def test_images_reconstructed_from_the_old_kspace_are_dropped(tmp_path: Path) -> None:
    src = tmp_path / "src.h5"
    ph.write(src, ph.phantom(1.0))
    with h5fx.File(src, "a") as f:
        f["reconstruction_rss"] = np.ones((ph.SLICES, ph.SIZE, ph.SIZE), np.float32)
    dest = tmp_path / "dst.h5"
    write_kspace_copy(src, dest, read_kspace(src), {})
    with h5fx.File(dest) as f:
        assert "reconstruction_rss" not in f
        assert list(f.attrs["dropped_kspace_derived_datasets"]) == ["reconstruction_rss"]


def test_the_copy_is_one_native_rewrite(tmp_path: Path, monkeypatch) -> None:
    from spectramr.data import kspace_copy as mod

    src = tmp_path / "src.h5"
    ph.write(src, ph.phantom(1.0))
    calls = []
    real = mod.native.rewrite_h5
    monkeypatch.setattr(
        mod.native, "rewrite_h5", lambda s, d, **kw: (calls.append(kw), real(s, d, **kw))[1]
    )
    write_kspace_copy(src, tmp_path / "dst.h5", read_kspace(src), {})
    assert len(calls) == 1 and calls[0]["chunks"] == {"kspace": (1, *read_kspace(src).shape[1:])}
    assert calls[0]["drop_prefix"] == ["reconstruction_"]
