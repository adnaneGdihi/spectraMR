"""``h5_attrs`` acquisition parameters are read through the native attribute probe."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.core import native_extension
from spectramr.data.readers import acquisition_metadata
from tests.unit.data.readers._native_fixtures import CountingExtension
from tests.utils.h5py_oracle import h5py


@pytest.mark.differential
def test_h5_root_attrs_reach_the_native_probe(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["kspace"] = np.zeros(2)
        f.attrs.update({"TE": 12.5, "TR": np.float32(400), "FA": "bad", "acquisition": "AXT1"})
    spy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", spy)
    assert acquisition_metadata._from_h5_attrs(tmp_path / "a.h5") == {"TE": 12.5, "TR": 400.0}
    assert spy.calls["hdf5_attrs"] == 1
