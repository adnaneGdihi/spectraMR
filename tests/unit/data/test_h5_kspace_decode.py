"""Every HDF5 k-space read route against one fixture matrix.

Each route is called as ``read(path, selector)``. Valid layouts give the expected
complex64 tensor bit for bit on every route; any other layout, and a selector outside
the slice range, raises. The expected values were pinned against the five readers
these routes replaced (``read_kspace``, ``complex_kspace`` and three inline decodes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.h5_kspace_decode import kspace_to_complex64
from spectramr.data.kspace_volume_stack import load_kspace_from_h5
from spectramr.data.m4raw.reads import _load_kspace
from tests.utils.h5_kspace_oracle import read_h5_kspace_complex64
from tests.utils.h5py_oracle import h5py

SHAPE = (3, 2, 4, 5)


def _complex(shape=SHAPE, dtype=np.complex64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def _write(path: Path, data: np.ndarray) -> Path:
    with h5py.File(path, "w") as f:
        f.create_dataset("kspace", data=data)
    return path


def _route_owner(path, sel):
    with h5py.File(path, "r") as f:
        return read_h5_kspace_complex64(f["kspace"], sel)


def _route_m4raw(path, sel):
    out = _load_kspace(path, sel)
    return out[0] if sel is not None else out


ROUTES = {
    "read_h5_kspace_complex64": _route_owner,
    "kspace_volume_stack": load_kspace_from_h5,
    "m4raw_dataset": _route_m4raw,
}

_STRUCT = np.dtype([("r", "<f4"), ("i", "<f4")])


def _valid_layouts() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``name -> (stored array, expected complex64 array)``."""
    c64, c128 = _complex(), _complex(dtype=np.complex128)
    pair32 = np.stack([c64.real, c64.imag], axis=-1).astype(np.float32)
    pair64 = np.stack([c128.real, c128.imag], axis=-1)
    struct = np.empty(SHAPE, _STRUCT)
    struct["r"], struct["i"] = c64.real, c64.imag
    single = _complex((3, 4, 5))
    return {
        "complex64": (c64, c64),
        "complex128": (c128, c128.astype(np.complex64)),
        "compound_r_i": (struct, c64),
        "float32_pair": (pair32, c64),
        "float64_pair": (pair64, pair64.astype(np.float32).view(np.complex64)[..., 0]),
        "single_coil": (single, single),
    }


VALID = _valid_layouts()
SELECTORS = [None, 1, slice(0, 2)]


@pytest.mark.differential
@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("layout", sorted(VALID))
@pytest.mark.parametrize("sel", SELECTORS, ids=["whole", "int", "range"])
def test_valid_layout_reads_the_same_complex64_tensor(tmp_path, route, layout, sel):
    if route != "read_h5_kspace_complex64" and isinstance(sel, slice):
        pytest.skip("this route reads one slice or the volume")
    stored, expected = VALID[layout]
    out = ROUTES[route](_write(tmp_path / "k.h5", stored), sel)
    want = torch.from_numpy(expected if sel is None else expected[sel])
    assert out.dtype == torch.complex64
    assert out.shape == want.shape
    assert torch.equal(out, want)


def _edge(tmp_path, kind: str) -> Path:
    if kind == "real_no_pair":
        return _write(tmp_path / "k.h5", np.ones(SHAPE, np.float32))
    if kind == "compound_other_names":
        data = np.zeros(SHAPE, np.dtype([("re", "<f4"), ("im", "<f4")]))
        return _write(tmp_path / "k.h5", data)
    return _write(tmp_path / "k.h5", _complex())


EDGES = {
    "negative_slice": IndexError,
    "past_last_slice": IndexError,
    "real_no_pair": ValueError,
    "compound_other_names": ValueError,
}
_EDGE_SELECTOR = {"negative_slice": -1, "past_last_slice": SHAPE[0]}


@pytest.mark.differential
@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("kind", sorted(EDGES))
def test_edge_input_raises_on_every_route(tmp_path, route, kind):
    expected = EDGES[kind]
    if (route, kind) == ("kspace_volume_stack", "compound_other_names"):
        expected = TypeError  # the reader facade cannot make a tensor of a foreign compound
    facade = route != "read_h5_kspace_complex64"  # that route reads through h5py directly
    if kind == "compound_other_names" and facade:
        expected = NotImplementedError  # the Rust reader names the compound it does not read
    with pytest.raises(expected):
        ROUTES[route](_edge(tmp_path, kind), _EDGE_SELECTOR.get(kind))


@pytest.mark.differential
@pytest.mark.parametrize("bad", [slice(-2, None), slice(0, -1), slice(0, 3, 2)])
def test_slice_range_with_negative_bound_or_stride_raises(tmp_path, bad):
    with pytest.raises(ValueError, match="non-negative bounds and step 1"):
        _route_owner(_write(tmp_path / "k.h5", _complex()), bad)


@pytest.mark.differential
def test_slice_range_past_the_end_is_clipped(tmp_path):
    out = _route_owner(_write(tmp_path / "k.h5", _complex()), slice(1, 99))
    assert torch.equal(out, torch.from_numpy(_complex()[1:]))


def test_kspace_to_complex64_names_the_rejected_layout():
    with pytest.raises(ValueError, match=r"float32 and shape \(3, 2, 4, 5\)"):
        kspace_to_complex64(np.ones(SHAPE, np.float32))


@pytest.fixture
def double_plan():
    from spectramr.data.precision import PrecisionPlan, active_precision, configure_precision

    before = active_precision()
    configure_precision(PrecisionPlan("double"))
    yield
    configure_precision(before)


@pytest.mark.differential
@pytest.mark.parametrize("route", ["kspace_volume_stack", "m4raw_dataset"])
@pytest.mark.parametrize("layout", ["complex128", "float64_pair"])
def test_double_precision_keeps_float64_kspace_bitwise(tmp_path, double_plan, route, layout):
    c128 = _complex(dtype=np.complex128)
    stored = c128 if layout == "complex128" else np.stack([c128.real, c128.imag], axis=-1)
    out = ROUTES[route](_write(tmp_path / "k.h5", stored), 1)
    assert out.dtype == torch.complex128
    assert torch.equal(out, torch.from_numpy(c128[1]))
