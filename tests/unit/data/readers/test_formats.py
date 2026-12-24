"""The reader table: content claims and sniffing run on the Rust probes."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.readers import Selector, read
from spectramr.data.readers.formats import is_ismrmrd_container
from spectramr.data.readers.registry import resolve_reader
from tests.utils.h5py_oracle import h5py


def _ismrmrd_container(path):
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        g.create_dataset("data", data=np.zeros(1))
        g.create_dataset("xml", data=[b"<ismrmrdHeader/>"])
    return path


def _fastmri_like(path):
    with h5py.File(path, "w") as f:
        f.create_dataset("kspace", data=np.arange(6, dtype=np.complex64).reshape(2, 3))
    return path


@pytest.mark.differential
def test_an_ismrmrd_container_is_claimed_ahead_of_the_h5_extension(tmp_path):
    path = _ismrmrd_container(tmp_path / "acq.h5")
    assert is_ismrmrd_container(path)
    assert resolve_reader(path).name == "ismrmrd"


@pytest.mark.differential
def test_a_fastmri_style_h5_still_reads_through_the_library(tmp_path):
    path = _fastmri_like(tmp_path / "fast.h5")
    assert not is_ismrmrd_container(path)
    assert tuple(read(path).array.shape) == (2, 3)


@pytest.mark.differential
def test_the_sniff_is_false_for_other_suffixes_and_missing_files(tmp_path):
    assert not is_ismrmrd_container(tmp_path / "missing.h5")
    other = _ismrmrd_container(tmp_path / "container.hdf")
    assert not is_ismrmrd_container(other)


@pytest.mark.differential
def test_include_on_a_reader_without_categories_raises(tmp_path) -> None:
    path = _fastmri_like(tmp_path / "fast.h5")
    with pytest.raises(ValueError, match=r"reader 'hdf5'.*takes no include"):
        read(path, Selector(include=("noise",)))


def test_the_sniff_walks_a_file_once_per_version(tmp_path, monkeypatch):
    from spectramr.data.readers import formats

    walks = []
    real = formats.headers.hdf5_rows
    monkeypatch.setattr(formats.headers, "hdf5_rows", lambda p: (walks.append(p), real(p))[1])
    path = _fastmri_like(tmp_path / "fast.h5")
    for _ in range(5):
        read(path)
    assert len(walks) == 1
    _ismrmrd_container(tmp_path / "new.h5").replace(path)  # a new version is sniffed again
    assert is_ismrmrd_container(path)
    assert len(walks) == 2


def test_a_failed_sniff_is_not_cached(tmp_path, monkeypatch):
    from spectramr.data.readers import formats

    path = _ismrmrd_container(tmp_path / "acq.h5")
    real, calls = formats.headers.hdf5_rows, []

    def flaky(p, *args):
        calls.append(p)
        if len(calls) == 1:
            raise OSError("transient")
        return real(p, *args)

    monkeypatch.setattr(formats.headers, "hdf5_rows", flaky)
    assert not is_ismrmrd_container(path)
    assert is_ismrmrd_container(path)


def test_png_takes_mode_and_a_reader_without_it_raises(tmp_path):
    path = _fastmri_like(tmp_path / "fast.h5")
    with pytest.raises(ValueError, match=r"reader 'hdf5'.*takes no mode"):
        read(path, Selector(mode="L"))
