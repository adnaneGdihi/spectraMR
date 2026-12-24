"""Each production npy/pt/cfl/mat read routed through ``read()``; the Rust function is observed to fire."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.core import native_extension
from spectramr.data import io_strategies
from spectramr.data.io_strategies import MatStrategy, load_tensor_from_file
from spectramr.data.readers.reader_backend import reader_backend_provenance
from tests.unit.data.readers._native_fixtures import CountingExtension
from tests.utils.h5py_oracle import h5py
from tests.utils.scipy_io_oracle import require_scipy_io


@pytest.fixture
def counted(monkeypatch):
    proxy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", proxy)
    return proxy


@pytest.mark.differential
def test_mat_loader_routes_through_rust_with_mat_key(tmp_path, counted) -> None:
    scipy_io = require_scipy_io()

    img = np.arange(6, dtype=np.float64).reshape(2, 3)
    scipy_io.savemat(tmp_path / "f.mat", {"img": img})
    native_out = MatStrategy().load(str(tmp_path / "f.mat"), metadata={"mat_key": "img"})
    assert counted.calls == {"read_mat": 1}
    assert native_out["metadata"]["format"] == "mat_v5"
    want = scipy_io.loadmat(str(tmp_path / "f.mat"))["img"]
    assert torch.equal(native_out["data"], torch.from_numpy(want).to(native_out["data"].dtype))


@pytest.mark.differential
def test_mat_loader_refuses_the_whole_container_under_native(tmp_path, counted) -> None:
    scipy_io = require_scipy_io()

    scipy_io.savemat(tmp_path / "f.mat", {"x": np.zeros((2, 2))})
    with pytest.raises(NotImplementedError, match="needs metadata mat_key"):
        MatStrategy().load(str(tmp_path / "f.mat"))
    assert counted.calls == {}


def test_tensor_files_route_through_rust(tmp_path, counted) -> None:
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.save(tmp_path / "a.npy", arr)
    torch.save(torch.arange(4.0), tmp_path / "t.pt")
    assert torch.equal(load_tensor_from_file(tmp_path / "a.npy"), torch.from_numpy(arr))
    assert torch.equal(load_tensor_from_file(tmp_path / "t.pt"), torch.arange(4.0))
    assert counted.calls == {"read_npy": 1, "read_pt": 1}


def test_sensitivity_map_routes_through_rust(tmp_path, counted) -> None:
    np.save(tmp_path / "s.npy", np.ones((2, 2), np.float64))
    out = io_strategies.NiftiStrategy().load_sensitivity(str(tmp_path / "s.npy"))
    assert counted.calls == {"read_npy": 1} and out.dtype == torch.float32


def test_a_pt_holding_a_dict_is_refused_under_native(tmp_path, counted) -> None:
    torch.save({"w": torch.ones(2)}, tmp_path / "d.pt")
    with pytest.raises(KeyError, match="not a tensor"):
        load_tensor_from_file(tmp_path / "d.pt")


def test_eval_builder_loads_npy_and_pt_through_rust(tmp_path, counted) -> None:
    from spectramr.data.builders.eval_dataset_builder import _load_npy, _load_pt

    np.save(tmp_path / "e.npy", np.zeros((2, 2), np.float64))
    torch.save(torch.zeros(2), tmp_path / "e.pt")
    assert _load_npy(tmp_path / "e.npy").dtype == torch.float32
    assert _load_pt(tmp_path / "e.pt").shape == (2,)
    assert counted.calls == {"read_npy": 1, "read_pt": 1}


def test_sites_routed_through_load_tensor_from_file_keep_the_library_values(
    tmp_path, counted
) -> None:
    from spectramr.data.builders.eval_dataset_builder import _load_npy

    arr = np.random.default_rng(1).random((2, 4, 4))  # float64 on disk
    np.save(tmp_path / "sub-0000_T2w_slice000.npy", arr)
    np.save(tmp_path / "s.npy", arr.astype(np.complex128))
    want = torch.from_numpy(arr).float()
    assert torch.equal(_load_npy(tmp_path / "sub-0000_T2w_slice000.npy"), want)
    sens = io_strategies.NiftiStrategy().load_sensitivity(str(tmp_path / "s.npy"))
    assert sens.dtype == torch.complex128  # complex maps are never downcast
    with pytest.raises(ValueError, match="Unsupported sensitivity map format"):
        io_strategies.NiftiStrategy().load_sensitivity(str(tmp_path / "s.NPY"))



@pytest.mark.differential
def test_a_v73_mat_has_the_hdf5_axes(tmp_path, counted) -> None:
    path = tmp_path / "v73.mat"
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)  # MATLAB dims
    with h5py.File(path, "w", userblock_size=512) as f:
        f.create_dataset("x", data=arr.T).attrs["MATLAB_class"] = np.bytes_(b"double")
    with open(path, "r+b") as fh:
        fh.write(b"MATLAB 7.3 MAT-file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM")
    out = MatStrategy().load(str(path), metadata={"mat_key": "x"})
    assert tuple(out["data"].shape) == (4, 3, 2)
    assert torch.equal(out["data"], torch.from_numpy(arr.T.copy()).to(out["data"].dtype))
    assert reader_backend_provenance()["equivalence_to_python"]["mat"] == "bitwise"
