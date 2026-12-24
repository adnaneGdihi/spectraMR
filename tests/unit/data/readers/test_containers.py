"""The container probes return what the h5py expressions they replaced returned."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.readers import containers
from tests.utils.h5py_oracle import h5py


def _attrs_file(path):
    with h5py.File(path, "w") as f:
        f["kspace"] = np.zeros((2, 3), np.complex64)
        f.attrs["acquisition"] = "CORPD_FBK"
        f.attrs["bytes"] = b"xyz"
        f.attrs["max"] = np.float32(2.5)
        f.attrs["count"] = 3
        f.attrs["shift"] = np.array([0.0, 1.5, -2.0])
        f.attrs["fixed_strings"] = np.array([b"a", b"bc"])
        f.attrs["vlen_strings"] = np.array(["a", "bc"], dtype=h5py.string_dtype())


def _assert_same(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    for key, value in want.items():
        assert type(got[key]) is type(value), key
        if isinstance(value, np.ndarray):
            assert got[key].dtype == value.dtype and np.array_equal(got[key], value), key
        else:
            assert got[key] == value, key


@pytest.mark.differential
def test_read_attrs_with_arrays_equals_dict_of_h5py_attrs(tmp_path):
    p = tmp_path / "a.h5"
    _attrs_file(p)
    with h5py.File(p, "r") as f:
        want = dict(f.attrs)
    _assert_same(containers.read_attrs(p, arrays=True), want)


@pytest.mark.differential
def test_read_attrs_default_lists_string_arrays(tmp_path):
    p = tmp_path / "a.h5"
    _attrs_file(p)
    got = containers.read_attrs(p)
    assert got["fixed_strings"] == [b"a", b"bc"] and got["vlen_strings"] == ["a", "bc"]


@pytest.mark.differential
@pytest.mark.parametrize("where", ["vlen_dataset", "fixed_dataset", "attribute", "both", None])
def test_read_ismrmrd_header_equals_the_h5py_expression(tmp_path, where):
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["kspace"] = np.zeros(2, np.float32)
        if where in ("vlen_dataset", "both"):
            f["ismrmrd_header"] = "<ismrmrdHeader/>"
        if where == "fixed_dataset":
            f["ismrmrd_header"] = np.bytes_(b"<fixed/>")
        if where in ("attribute", "both"):
            f.attrs["ismrmrd_header"] = "<fromAttr/>"
    with h5py.File(p, "r") as f:
        want = f["ismrmrd_header"][()] if "ismrmrd_header" in f else f.attrs.get("ismrmrd_header")
    got = containers.read_ismrmrd_header(p)
    assert type(got) is type(want) and got == want
    assert containers.read_ismrmrd_header(p, containers.read_attrs(p)) == want


def _keys_file(path):
    with h5py.File(path, "w") as f:
        f.create_dataset("kspace", data=np.zeros((2, 3, 4), np.complex64), chunks=(2, 3, 1),
                         compression="gzip", compression_opts=4)  # fmt: skip
        f["reconstruction_rss"] = np.zeros((2, 3))
        f.create_group("g")


@pytest.mark.differential
def test_root_keys_and_dataset_info_equal_h5py(tmp_path):
    _keys_file(tmp_path / "k.h5")
    info = containers.dataset_info(tmp_path / "k.h5", "kspace")
    with h5py.File(tmp_path / "k.h5", "r") as f:
        assert containers.root_keys(tmp_path / "k.h5") == list(f.keys())
        ds = f["kspace"]
        want = (ds.shape, ds.chunks, ds.compression, ds.compression_opts, ds.shuffle)
    assert (info["shape"], info["chunks"], info["compression"], info["compression_opts"],
            info["shuffle"]) == want  # fmt: skip


def test_resolve_key_prefers_in_order_and_refuses_to_guess(tmp_path):
    _keys_file(tmp_path / "k.h5")
    with h5py.File(tmp_path / "one.h5", "w") as f:
        f["only"] = np.zeros(2)
    assert containers.resolve_key(tmp_path / "k.h5", ["zz", "reconstruction_rss", "kspace"]) == (
        "reconstruction_rss"
    )
    assert containers.resolve_key(tmp_path / "one.h5", None) == "only"
    with pytest.raises(ValueError, match="refusing to guess"):
        containers.resolve_key(tmp_path / "k.h5", None)
