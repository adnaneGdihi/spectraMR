"""The two HDF5 k-space routes production trains on read through Rust, and what each opens."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data import precision
from spectramr.data.io_strategies import FastMRIH5Strategy
from spectramr.data.m4raw.reads import _load_kspace
from spectramr.data.precision import PrecisionPlan
from spectramr.data.readers import file_facts
from tests.utils.h5py_oracle import h5py

_SHAPE = (3, 2, 4, 5)  # (slices, coils, H, W)


def _kspace(kind: str) -> np.ndarray:
    r = np.random.default_rng(0)
    if kind == "complex64":
        return (r.standard_normal(_SHAPE) + 1j * r.standard_normal(_SHAPE)).astype(np.complex64)
    if kind == "complex128":
        return r.standard_normal(_SHAPE) + 1j * r.standard_normal(_SHAPE)
    if kind == "pair32":
        return r.standard_normal((*_SHAPE, 2)).astype(np.float32)
    if kind == "pair64":
        return r.standard_normal((*_SHAPE, 2))
    if kind == "int16":
        return r.integers(-100, 100, _SHAPE).astype(np.int16)
    raise AssertionError(kind)


KINDS = ["complex64", "complex128", "pair32", "pair64", "int16"]


@pytest.fixture
def store(tmp_path):
    def make(kind: str):
        path = tmp_path / f"{kind}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("kspace", data=_kspace(kind))
            f.create_dataset(
                "reconstruction_rss", data=np.ones(_SHAPE[:1] + _SHAPE[2:], np.float32)
            )
            f.create_dataset("ismrmrd_header", data="<xml/>")
            f.attrs["acquisition"] = "AXT2"
        return path

    file_facts.forget_facts()
    return make


def _expected(kind: str, slice_index, dtype) -> torch.Tensor:
    """The stored k-space as the strategies hold it: a trailing (real, imag) pair is complex."""
    data = _kspace(kind)
    if slice_index is not None:
        data = data[slice_index : slice_index + 1]
    t = torch.from_numpy(data)
    if kind.startswith("pair"):
        t = torch.complex(t[..., 0], t[..., 1])
    return t.to(dtype)


@pytest.mark.parametrize("mode", ["single", "double"])
@pytest.mark.parametrize("slice_index", [None, 1])
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "int16"])
def test_m4raw_kspace_equals_the_stored_values(store, kind, slice_index, mode):
    path = store(kind)
    precision.configure_precision(PrecisionPlan(mode))
    try:
        got = _load_kspace(path, slice_index)
    finally:
        precision.configure_precision(PrecisionPlan())
    assert torch.equal(got, _expected(kind, slice_index, got.dtype))


@pytest.mark.parametrize("mode", ["single", "double"])
@pytest.mark.parametrize("slice_index", [None, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_fastmri_load_equals_the_stored_values(store, kind, slice_index, mode):
    path = store(kind)
    meta = None if slice_index is None else {"slice_index": slice_index}
    precision.configure_precision(PrecisionPlan(mode))
    try:
        got = FastMRIH5Strategy().load(str(path), meta)
    finally:
        precision.configure_precision(PrecisionPlan())
    want = _expected(kind, slice_index, got["kspace"].dtype)
    if slice_index is not None:
        want = want[0]
    assert torch.equal(got["kspace"], want)
    assert got["header"] == b"<xml/>" and got["metadata"]["acquisition"] == "AXT2"


@pytest.mark.parametrize("slice_index", [None, 1])
def test_the_post_read_rule_for_integer_storage_differs_between_the_two_routes(store, slice_index):
    # M4Raw takes the one decode owner's rule (7c43f504b8): a real store without a trailing
    # (real, imag) pair raises. FastMRI holds it as stored.
    path = store("int16")
    with pytest.raises(ValueError, match="neither complex nor real"):
        _load_kspace(path, slice_index)
    assert FastMRIH5Strategy().load(str(path))["kspace"].dtype == torch.int16


def test_errors_have_the_expected_types(store, tmp_path):
    path = store("complex64")
    with h5py.File(tmp_path / "nokey.h5", "w") as f:
        f.create_dataset("other", data=np.zeros(3, np.float32))
    with pytest.raises(KeyError):
        _load_kspace(tmp_path / "nokey.h5")
    for bad in (99, -1):
        with pytest.raises(IndexError):
            _load_kspace(path, bad)
        with pytest.raises(IndexError):
            FastMRIH5Strategy().load(str(path), {"slice_index": bad})
    assert FastMRIH5Strategy().load(str(tmp_path / "nokey.h5"))["kspace"] is None


class _Counted(h5py.File):
    opened = 0

    def __init__(self, *args, **kwargs):
        type(self).opened += 1
        super().__init__(*args, **kwargs)


@pytest.fixture
def opens(monkeypatch):
    _Counted.opened = 0
    monkeypatch.setattr(h5py, "File", _Counted)


@pytest.mark.differential
def test_a_kspace_read_opens_nothing_through_h5py(store, opens):
    path = store("complex64")
    _Counted.opened = 0  # the fixture's own write is not a read
    for _ in range(3):
        _load_kspace(path, 1)
    assert _Counted.opened == 0


@pytest.mark.differential
def test_a_fastmri_read_opens_nothing_through_h5py(store, opens):
    path = store("complex64")
    _Counted.opened = 0  # the fixture's own write is not a read
    outs = [FastMRIH5Strategy().load(str(path), {"slice_index": 1}) for _ in range(3)]
    assert _Counted.opened == 0
    for out in outs:
        assert out["header"] == b"<xml/>" and out["metadata"] == {
            "acquisition": "AXT2",
            "slice_index": 1,
        }
