"""HDF5 reader: equals h5py, selector reads the selection, ``out=`` is filled in place."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.readers import Selector, read
from tests.unit.data.readers._equality import assert_record_equals
from tests.utils import h5_fixture as h5fx
from tests.utils.h5py_oracle import h5py


@pytest.fixture
def h5(tmp_path):
    rng = np.random.default_rng(0)
    kspace = (rng.standard_normal((3, 4, 8, 6)) + 1j * rng.standard_normal((3, 4, 8, 6))).astype(
        np.complex64
    )
    rss = rng.standard_normal((3, 8, 6)).astype(np.float32)
    p = tmp_path / "file.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("kspace", data=kspace, chunks=(1, 4, 8, 6))
        f["reconstruction_rss"] = rss
        f["kspace"].attrs["norm"] = 2.5
        f.attrs["acquisition"] = "AXT2"
    return p, kspace, rss


@pytest.mark.differential
def test_equals_h5py_for_whole_and_selected_reads(h5) -> None:
    p, kspace, rss = h5
    with h5fx.File(p, "r") as f:
        whole, part = f["kspace"][()], f["kspace"][1, :, 2:5]
    assert_record_equals(read(p, Selector(key="kspace")), whole)
    assert_record_equals(read(p, Selector(index=(1, slice(None), slice(2, 5)), key="kspace")), part)
    assert_record_equals(read(p, Selector(key="reconstruction_rss")), rss)
    record = read(p, Selector(index=(0,), key="kspace"))
    assert record.attrs["shape_on_disk"] == kspace.shape
    assert record.attrs["h5_attrs"] == {"norm": 2.5}
    assert read(p, Selector(index=(0,), key="reconstruction_rss")).attrs["h5_attrs"] == {}


@pytest.mark.differential
def test_root_attrs_and_shape_come_from_an_empty_selection(h5) -> None:
    """A header-only read: the root attributes (as the native reader returns them) and the shape."""
    p, kspace, _ = h5
    record = read(p, Selector(index=(slice(0, 0),), key="kspace"))
    with h5fx.File(p, "r") as f:
        want = dict(f.attrs)
    assert record.attrs["file_attrs"] == want == {"acquisition": "AXT2"}
    assert record.attrs["shape_on_disk"] == kspace.shape and record.array.numel() == 0


def test_a_rewritten_file_is_read_with_its_new_attributes(tmp_path) -> None:
    """The attributes are kept per file version; a rewrite (new inode) re-reads them."""
    import os

    p = tmp_path / "f.h5"
    for value in (1, 2):
        tmp = tmp_path / f"tmp{value}.h5"
        with h5fx.File(tmp, "w") as f:
            f["kspace"] = np.zeros((2, 3), np.float32)
            f.attrs["v"] = value
            f["kspace"].attrs["w"] = value
        os.replace(tmp, p)
        for _ in range(2):
            record = read(p, Selector(index=(0,), key="kspace"))
            assert record.attrs["file_attrs"] == {"v": value}
            assert record.attrs["h5_attrs"] == {"w": value}
    record.attrs["file_attrs"]["v"] = 99
    assert read(p, Selector(index=(0,), key="kspace")).attrs["file_attrs"] == {"v": 2}


def test_out_is_filled_in_place(h5) -> None:
    p, kspace, _ = h5
    out = torch.empty((4, 8, 6), dtype=torch.complex64)
    ptr = out.data_ptr()
    record = read(p, Selector(index=(2,), key="kspace"), out=out)
    assert record.array is out and out.data_ptr() == ptr
    assert torch.equal(out, torch.from_numpy(kspace[2]))


@pytest.mark.differential
@pytest.mark.parametrize(
    "out",
    [
        torch.empty((4, 8, 5), dtype=torch.complex64),
        torch.empty((4, 8, 6), dtype=torch.complex128),
        torch.empty((4, 6, 8), dtype=torch.complex64).transpose(1, 2),
    ],
    ids=["shape", "dtype", "non_contiguous"],
)
def test_out_mismatch_raises(h5, out) -> None:
    with pytest.raises(ValueError, match="out"):
        read(h5[0], Selector(index=(2,), key="kspace"), out=out)


@pytest.mark.differential
def test_headers_list_every_dataset_without_reading_it(h5) -> None:
    from spectramr.data.readers import read_headers

    p, kspace, rss = h5
    with h5py.File(p, "a") as f:
        f["group/ismrmrd_header"] = np.bytes_(b"<xml/>")
    headers = {h.key: (h.shape, str(h.dtype)) for h in read_headers(p)}
    assert headers == {
        "kspace": (kspace.shape, "complex64"),
        "reconstruction_rss": (rss.shape, "float32"),
        "group/ismrmrd_header": ((), "|S6"),
    }


def test_headers_skip_links_and_aliases_as_visititems_does(tmp_path) -> None:
    from spectramr.data.readers import read_headers

    p = tmp_path / "links.h5"
    with h5py.File(p, "w") as f:
        f["g/x"] = np.zeros((2, 3))
        f["hard"] = f["g/x"]
        f["soft"] = h5py.SoftLink("/g/x")
        f["g/up"] = h5py.SoftLink("/g")  # a cycle when followed
        f["ext"] = h5py.ExternalLink("other.h5", "/y")
    seen: list[str] = []
    with h5py.File(p) as f:
        f.visititems(lambda n, o: seen.append(n) if isinstance(o, h5py.Dataset) else None)
    assert [h.key for h in read_headers(p)] == seen == ["g/x"]
